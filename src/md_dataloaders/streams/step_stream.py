"""The step-keyed walk over one build's ragged-array shards (:mod:`md_dataloaders.format.ragged_array`).

A :class:`StepSpec` fixes everything about one build's part of a batch; :mod:`mixed_step_stream` turns one or more of
them into batches, and batch ``g`` is a pure function of the specs and ``g``.

The build's part of host-local batch ``g`` concatenates, in stream order, sub-batch ``g`` of each of the host's
``num_streams`` streams (samples ``[g * sub, (g + 1) * sub)`` of each, ``sub = batch_size // num_streams``), so every
batch mixes ``num_streams`` shards and a resume is ``start_step = g``. Workers only split the streams between them
(a contiguous block each), so the output is the same for any worker count that divides ``num_streams``, including
none (:mod:`step_grain` is the Grain adapter).

Layout of epoch ``e``: the shards are permuted by ``[seed, SHARD_TAG, source_id, e]`` and dealt round-robin to the
``num_streams * host_count`` global streams (host ``h``'s local stream ``s`` is global stream ``h * num_streams + s``);
the trailing ``num_shards % (num_streams * host_count)`` shards are held out of that epoch, a different set each epoch.
A stream visits its shards in order, one whole shard in RAM at a time (the next loads in a background thread), drawing
its ``K`` samples in a permutation keyed by ``[seed, FILE_TAG, source_id, e, shard]``. Sub-batches may span shard and
epoch boundaries. The stream is infinite.

Each sample is decoded (:func:`ragged_array.make_sample_decoder`), passed through the build's ``enrich`` hook if
the spec has one (:class:`Enrich`, e.g. :class:`md_dataloaders.sources.simulations.SimulationsMetadata`, which adds
the sequence, simulation configuration and COM radius), then passed with its own generator to the caller's
``transform(sample, rng)``; the generator is ``default_rng([seed, AUG_TAG, source_id, e, shard, file])`` (``file``: the
sample's index in the shard), so augmentations replay on a resume and do not depend on the worker count,
``num_streams`` or the host count. The caller's ``batch(samples)`` then turns one worker's transformed samples of a
step into a dict of arrays with the samples as the leading axis; a step's worker outputs are concatenated along it
(:func:`merge_batches`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from md_dataloaders.format.ragged_array import RaggedArrayShards, ragged_array_fingerprints

# RNG domains, so the shard layout, the in-shard order and the augmentations never share a key
SHARD_TAG, FILE_TAG, AUG_TAG = 1, 2, 3

Transform = Callable[[dict[str, Any], np.random.Generator], dict[str, Any]]


class Enrich(Protocol):
    """A source's hook adding per-build metadata to each decoded sample (picklable: Grain workers get a copy)."""

    requires: tuple[str, ...]  # the per-sample fields it reads

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        """The sample with the metadata added."""
        ...

    def fingerprint(self) -> dict[str, str]:
        """What it depends on, recorded with the step and compared on resume."""
        ...


Batch = Callable[[list[dict[str, Any]]], dict[str, Any]]


@dataclass(frozen=True)
class StepSpec:
    """Everything that fixes the batches.

    Args:
        shards: From :func:`ragged_array.load_ragged_array_shards`.
        batch_size: Per host; ``num_streams`` must divide it.
        num_streams: Streams per host, i.e. shards mixed in every batch.
        seed: Seeds the shard layout, the in-shard orders and the per-sample generators.
        source_id: Distinguishes this stream's keys from another source's.
        host_index: This host (``jax.process_index()``).
        host_count: Hosts sharing the shards (``jax.process_count()``); ``num_streams * host_count <= num_shards``.
        fields: Per-sample fields decoded, default all of ``shards.fields`` (must include ``enrich.requires``).
        enrich: The source's per-sample metadata hook (e.g. ``load_simulations(shards)``), or ``None``.
    """

    shards: RaggedArrayShards
    batch_size: int
    num_streams: int = 16
    seed: int = 0
    source_id: int = 0
    host_index: int = 0
    host_count: int = 1
    fields: tuple[str, ...] | None = None
    enrich: Enrich | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", self.shards.check_fields(self.fields))
        if self.num_streams <= 0 or self.batch_size <= 0 or self.batch_size % self.num_streams:
            raise ValueError(
                f"batch_size {self.batch_size} must be a positive multiple of num_streams {self.num_streams}"
            )
        if not 0 <= self.host_index < self.host_count:
            raise ValueError(f"host_index {self.host_index} out of range for host_count {self.host_count}")
        if self.total_streams > len(self.shards.paths):
            raise ValueError(
                f"{self.num_streams} streams x {self.host_count} hosts need at least {self.total_streams} "
                f"shards, there are {len(self.shards.paths)}"
            )
        needs = self.enrich.requires if self.enrich is not None else ()
        if missing := [f for f in needs if f not in self.fields]:
            raise ValueError(f"fields must include {missing}: the enrich hook reads them")

    @property
    def sub(self) -> int:
        """Samples each stream contributes to a batch."""
        return self.batch_size // self.num_streams

    @property
    def total_streams(self) -> int:
        """Streams across all hosts."""
        return self.num_streams * self.host_count

    @property
    def shards_per_stream(self) -> int:
        """Shards each stream visits per epoch."""
        return len(self.shards.paths) // self.total_streams


def epoch_shard_order(spec: StepSpec, epoch: int) -> np.ndarray:
    """The permutation of all shards dealt out in ``epoch``."""
    return np.random.default_rng([spec.seed, SHARD_TAG, spec.source_id, epoch]).permutation(len(spec.shards.paths))


def stream_shards(spec: StepSpec, epoch: int, stream: int, order: np.ndarray | None = None) -> list[int]:
    """The shards host-local ``stream`` visits in ``epoch``, in order."""
    order = epoch_shard_order(spec, epoch) if order is None else order
    gs = spec.host_index * spec.num_streams + stream
    return order[: spec.shards_per_stream * spec.total_streams][gs :: spec.total_streams].tolist()


def file_order(spec: StepSpec, epoch: int, shard: int) -> np.ndarray:
    """The order ``shard``'s samples are drawn in during ``epoch``."""
    return np.random.default_rng([spec.seed, FILE_TAG, spec.source_id, epoch, shard]).permutation(
        spec.shards.samples_per_shard
    )


def sample_rng(spec: StepSpec, epoch: int, shard: int, file: int) -> np.random.Generator:
    """The generator passed to ``transform`` with sample ``file`` of ``shard`` drawn in ``epoch``."""
    return np.random.default_rng([spec.seed, AUG_TAG, spec.source_id, epoch, shard, file])


def step_fingerprint(spec: StepSpec) -> dict[str, str]:
    """What the batches depend on, to record with the step and compare on resume.

    Not the worker count, which does not change them, and not the hooks, which are the parent's to fingerprint.
    """
    return {
        **ragged_array_fingerprints(spec.shards),
        **(spec.enrich.fingerprint() if spec.enrich is not None else {}),
        "step_num_streams": str(spec.num_streams),
        "step_batch_size": str(spec.batch_size),
        "step_host_count": str(spec.host_count),
        "step_seed": str(spec.seed),
        "step_source_id": str(spec.source_id),
        "step_fields": ",".join(spec.fields),
    }


class _Stream:
    """One stream's walk.

    Its sample ``t`` is visit ``t // K`` (epoch, slot), position ``t % K`` of that visit's file order. The current
    visit's shard is in RAM and the next one loads in a background thread.
    """

    def __init__(self, spec: StepSpec, stream: int) -> None:
        self.spec, self.stream = spec, stream
        self._orders: dict[int, list[int]] = {}  # epoch -> shard list, the last two epochs
        self._visits: dict[int, Future] = {}  # visit -> (shard arrays, file order)
        self._pool: ThreadPoolExecutor | None = None

    def _shard_of(self, visit: int) -> tuple[int, int]:
        epoch, slot = divmod(visit, self.spec.shards_per_stream)
        if epoch not in self._orders:
            self._orders = {e: o for e, o in self._orders.items() if e >= epoch - 1}
            self._orders[epoch] = stream_shards(self.spec, epoch, self.stream)
        return epoch, self._orders[epoch][slot]

    def _load(self, visit: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        epoch, shard = self._shard_of(visit)
        arrays = self.spec.shards.load(shard, self.spec.fields)
        return arrays, file_order(self.spec, epoch, shard)

    def _get(self, visit: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(1)
        for v in (visit, visit + 1):  # this visit, and prefetch the next
            if v not in self._visits:
                self._shard_of(v)  # in this thread: the order cache is not shared with the loader thread
                self._visits[v] = self._pool.submit(self._load, v)
        for v in [v for v in self._visits if v < visit]:
            self._visits.pop(v).cancel()
        return self._visits[visit].result()

    def take(self, start: int, n: int) -> Iterator[tuple[int, int, int, dict[str, np.ndarray]]]:
        """``(epoch, shard, file, shard arrays)`` of the stream's samples ``[start, start + n)``."""
        k = self.spec.shards.samples_per_shard
        for t in range(start, start + n):
            visit, j = divmod(t, k)
            arrays, order = self._get(visit)
            epoch, shard = self._shard_of(visit)
            yield epoch, shard, int(order[j]), arrays

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
        self._visits.clear()


def worker_streams(num_streams: int, worker: int, num_workers: int) -> range:
    """The contiguous block of streams ``worker`` of ``num_workers`` owns."""
    if num_workers <= 0 or num_streams % num_workers:
        raise ValueError(f"num_workers {num_workers} must divide num_streams {num_streams}")
    per = num_streams // num_workers
    return range(worker * per, (worker + 1) * per)


def _leaves(tree: Any, path: str = "") -> list[tuple[str, Any]]:
    if isinstance(tree, dict):
        return [leaf for k in sorted(tree) for leaf in _leaves(tree[k], f"{path}/{k}")]
    return [(path, tree)]


def batch_signature(tree: dict[str, Any]) -> tuple:
    """Paths, dtypes and trailing shapes of a ``batch`` output: what every call must share to be concatenated.

    Raises:
        ValueError: A leaf is not an array with at least one axis.
    """
    sig = []
    for path, leaf in _leaves(tree):
        if not isinstance(leaf, np.ndarray) or leaf.ndim == 0:
            raise ValueError(
                f"batch output leaf {path or '/'} is {type(leaf).__name__} {np.shape(leaf)}: every leaf "
                "must be an array with the samples as its leading axis"
            )
        sig.append((path, leaf.dtype.str, leaf.shape[1:]))
    return tuple(sig)


def merge_batches(parts: Sequence[dict[str, Any]], expected: tuple | None = None) -> dict[str, Any]:
    """Concatenate the worker outputs of one step along axis 0, in order.

    Raises:
        ValueError: The parts (or a part and ``expected``, a :func:`batch_signature`) differ in structure, dtype or
            trailing shape.
    """
    sigs = [batch_signature(p) for p in parts]
    want = expected if expected is not None else sigs[0]
    for i, sig in enumerate(sigs):
        if sig != want:
            diff = sorted(set(sig) ^ set(want))[:4]
            raise ValueError(
                f"the batch hook's output changed structure (part {i}): {diff} differ between calls; "
                "every call must give the same leaves, dtypes and trailing shapes"
            )

    def cat(*xs: Any) -> Any:
        if isinstance(xs[0], dict):
            return {k: cat(*(x[k] for x in xs)) for k in xs[0]}
        return np.concatenate(xs, axis=0)

    return cat(*parts) if len(parts) > 1 else parts[0]
