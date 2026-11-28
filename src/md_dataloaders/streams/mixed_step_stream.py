"""A step-keyed stream mixing several ragged-array builds at fixed per-batch quotas (:mod:`step_stream` per source).

Batch ``g`` of the mix holds batch ``g`` of every source: source ``k`` contributes its own ``batch_size`` samples from
its own ``num_streams`` streams, so the mix proportions are ``batch_size_k / sum(batch_size)`` exactly, in every batch,
and batch ``g`` stays a pure function of ``(mix, g)``: a resume is ``start_step = g``. Each source walks its shards
as it would alone (:mod:`step_stream`'s layout, in-shard order and per-sample generators, all keyed by its
``source_id``), so a small source simply cycles through more epochs than a large one.

Order within a batch: stream ``s`` of source ``k`` is placed at ``(s / num_streams_k, k)``, each stream's
``sub``-batch kept together. Worker ``w`` of ``W`` owns the streams of every source in ``[w / W, (w + 1) / W)``, so
concatenating the workers' outputs gives this order for any ``W`` that divides every source's ``num_streams``: the
batches do not depend on the worker count, and the sources may use different stream counts (a stream holds about two
shards in RAM). A mix may hold one source.

Every sample gets ``source_idx`` (0-d int16, the source's position in the mix) after its source's ``enrich`` hook and
before ``transform``: ``simulation_id`` and ``seq_idx`` are per build.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from md_dataloaders.format.ragged_array import make_sample_decoder
from md_dataloaders.streams.step_stream import (
    Batch,
    StepSpec,
    Transform,
    _Stream,
    batch_signature,
    merge_batches,
    sample_rng,
    step_fingerprint,
    worker_streams,
)


@dataclass(frozen=True)
class MixedStepSpec:
    """The sources of a mix, in order; each one's ``batch_size`` is its quota of every host batch.

    Raises:
        ValueError: No source, a ``source_id`` used twice (two sources would share their random keys), or sources
            that differ in ``seed``, ``host_index`` or ``host_count``.
    """

    sources: tuple[StepSpec, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "sources", tuple(self.sources))
        if not self.sources:
            raise ValueError("a mix needs at least one source")
        ids = [s.source_id for s in self.sources]
        if len(set(ids)) != len(ids):
            raise ValueError(f"the sources of a mix need distinct source_id, got {ids}")
        for name in ("seed", "host_index", "host_count"):
            values = {getattr(s, name) for s in self.sources}
            if len(values) > 1:
                raise ValueError(f"the sources of a mix must share {name}, got {sorted(values)}")

    @property
    def batch_size(self) -> int:
        """Samples per host batch, all sources together."""
        return sum(s.batch_size for s in self.sources)


def check_num_workers(mix: MixedStepSpec, num_workers: int) -> None:
    """``num_workers`` splits every source's streams evenly.

    Raises:
        ValueError: It does not divide some source's ``num_streams``.
    """
    for spec in mix.sources:
        worker_streams(spec.num_streams, 0, num_workers)


def mixed_streams(mix: MixedStepSpec, worker: int = 0, num_workers: int = 1) -> list[tuple[int, int]]:
    """``(source index, stream)`` of every stream ``worker`` of ``num_workers`` owns, in batch order.

    Raises:
        ValueError: ``num_workers`` does not divide some source's ``num_streams``.
    """
    owned = [
        (Fraction(s, spec.num_streams), k, s)
        for k, spec in enumerate(mix.sources)
        for s in worker_streams(spec.num_streams, worker, num_workers)
    ]
    return [(k, s) for _, k, s in sorted(owned)]


def mixed_step_fingerprint(mix: MixedStepSpec) -> dict[str, str]:
    """What the batches depend on: every source's :func:`step_stream.step_fingerprint`, keyed ``source<k>/...``."""
    out = {"mix_num_sources": str(len(mix.sources))}
    for k, spec in enumerate(mix.sources):
        out.update({f"source{k}/{name}": value for name, value in step_fingerprint(spec).items()})
    return out


class MixedStepIterator:
    """Batches ``start_step, start_step + 1, ...`` of the streams ``worker`` of ``num_workers`` owns.

    Each step is one ``batch(samples)`` over their transformed samples in :func:`mixed_streams` order. Nothing is
    read until the first ``next``.
    """

    def __init__(
        self,
        mix: MixedStepSpec,
        transform: Transform,
        batch: Batch,
        start_step: int = 0,
        worker: int = 0,
        num_workers: int = 1,
    ) -> None:
        if start_step < 0:
            raise ValueError(f"start_step must be non-negative, got {start_step}")
        self.mix, self.transform, self.batch = mix, transform, batch
        self.step = start_step
        self.stream_ids = mixed_streams(mix, worker, num_workers)
        self._streams: list[tuple[int, _Stream]] | None = None
        self._decoders = [make_sample_decoder(spec.fields) for spec in mix.sources]

    def __iter__(self) -> MixedStepIterator:
        return self

    def __next__(self) -> dict[str, Any]:
        if self._streams is None:
            self._streams = [(k, _Stream(self.mix.sources[k], s)) for k, s in self.stream_ids]
        samples = []
        for k, stream in self._streams:
            spec, decode = self.mix.sources[k], self._decoders[k]
            for epoch, shard, file, arrays in stream.take(self.step * spec.sub, spec.sub):
                sample = decode(arrays, file)
                if spec.enrich is not None:
                    sample = spec.enrich(sample)
                sample["source_idx"] = np.asarray(k, dtype=np.int16)
                samples.append(self.transform(sample, sample_rng(spec, epoch, shard, file)))
        self.step += 1
        return self.batch(samples)

    def close(self) -> None:
        """Stop the streams' background loads."""
        for _, stream in self._streams or ():
            stream.close()
        self._streams = None


class LocalMixedStepStream:
    """The host's mixed batches with every stream in this process: the reference the Grain path must equal."""

    def __init__(self, mix: MixedStepSpec, transform: Transform, batch: Batch, start_step: int = 0) -> None:
        self._it = MixedStepIterator(mix, transform, batch, start_step)
        self._sig: tuple | None = None

    def __iter__(self) -> LocalMixedStepStream:
        return self

    def __next__(self) -> dict[str, Any]:
        out = next(self._it)
        if self._sig is None:
            self._sig = batch_signature(out)
        return merge_batches([out], self._sig)

    def close(self) -> None:
        """Close the underlying iterator."""
        self._it.close()
