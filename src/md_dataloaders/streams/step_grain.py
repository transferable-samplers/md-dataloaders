"""Grain adapter of the mixed step stream (:mod:`mixed_step_stream`).

``W`` worker processes each own a contiguous block of every build's streams, and a merge concatenates their outputs
of a step into the batch :class:`md_dataloaders.streams.mixed_step_stream.LocalMixedStepStream` gives.

``mp_prefetch`` slices its parent ``slice(w, None, W)`` in worker ``w`` (via ``set_slice``) and interleaves the workers
round-robin from worker 0. That is how a worker learns ``(w, W)``; it relies on Grain internals, so Grain is pinned and
the tests check that ``W in {0, 1, 2, 4}`` give identical batches.
"""

from __future__ import annotations

from typing import Any

import grain

from md_dataloaders.streams.mixed_step_stream import MixedStepIterator, MixedStepSpec, check_num_workers
from md_dataloaders.streams.step_stream import Batch, Transform, batch_signature, merge_batches


class MixedStepGrainDataset(grain.IterDataset):
    """The mixed step stream's per-worker outputs: each element is one worker's ``batch`` of one step.

    Before ``mp_prefetch`` slices it, it is the whole host (every stream in one element per step).
    """

    def __init__(self, mix: MixedStepSpec, transform: Transform, batch: Batch, start_step: int = 0) -> None:
        super().__init__()
        self.mix, self.transform, self.batch, self.start_step = mix, transform, batch, start_step
        self.worker, self.num_workers = 0, 1

    def set_slice(self, sl: slice, sequential_slice: bool = False) -> None:
        """Take this worker's ``(w, W)`` from mp_prefetch's ``slice(w, None, W)``."""
        if sequential_slice or sl.stop is not None:
            raise ValueError(f"the step stream supports only mp_prefetch's strided worker slices, got {sl}")
        self.worker, self.num_workers = sl.start or 0, sl.step or 1
        check_num_workers(self.mix, self.num_workers)

    def __iter__(self) -> _StepGrainIterator:
        return _StepGrainIterator(
            MixedStepIterator(self.mix, self.transform, self.batch, self.start_step, self.worker, self.num_workers)
        )

    def __str__(self) -> str:
        return f"MixedStepGrainDataset(worker={self.worker}/{self.num_workers}, start_step={self.start_step})"


class _StepGrainIterator(grain.DatasetIterator):
    def __init__(self, it: MixedStepIterator) -> None:
        super().__init__()
        self._it = it

    def __next__(self) -> dict[str, Any]:
        return next(self._it)

    def get_state(self) -> dict[str, Any]:
        return {"step": self._it.step}

    def set_state(self, state: dict[str, Any]) -> None:
        raise NotImplementedError("resume a step stream by building it with start_step, not set_state")

    def close(self) -> None:
        self._it.close()


class _MergeDataset(grain.IterDataset):
    """Groups the next ``num_workers`` elements (one step's worker outputs, in worker order) into one batch."""

    def __init__(self, parent: grain.IterDataset, num_workers: int) -> None:
        super().__init__(parent)
        self.num_workers = num_workers

    def __iter__(self) -> _MergeIterator:
        return _MergeIterator(self._parent.__iter__(), self.num_workers)


class _MergeIterator(grain.DatasetIterator):
    def __init__(self, parent: grain.DatasetIterator, num_workers: int) -> None:
        super().__init__(parent)
        self.num_workers = num_workers
        self._sig: tuple | None = None

    def __next__(self) -> dict[str, Any]:
        parts = [next(self._parent) for _ in range(self.num_workers)]
        if self._sig is None:
            self._sig = batch_signature(parts[0])
        return merge_batches(parts, self._sig)

    def get_state(self) -> dict[str, Any]:
        return self._parent.get_state()

    def set_state(self, state: dict[str, Any]) -> None:
        raise NotImplementedError("resume a step stream by building it with start_step, not set_state")


def mixed_step_grain_dataset(
    mix: MixedStepSpec,
    transform: Transform,
    batch: Batch,
    start_step: int = 0,
    num_workers: int = 0,
    per_worker_buffer_size: int = 2,
) -> grain.IterDataset:
    """The host's merged mixed batches from ``start_step`` on, transformed in ``num_workers`` processes (0: this one).

    ``num_workers`` must divide every source's ``num_streams``; it does not change the batches. ``transform`` and
    ``batch`` must be picklable (module-level functions, ``functools.partial`` of them, or instances of module-level
    classes): Grain spawns its workers.
    """
    ds = MixedStepGrainDataset(mix, transform, batch, start_step)
    if num_workers == 0:
        return _MergeDataset(ds, 1)
    check_num_workers(mix, num_workers)
    options = grain.multiprocessing.MultiprocessingOptions(
        num_workers=num_workers, per_worker_buffer_size=per_worker_buffer_size
    )
    return _MergeDataset(ds.mp_prefetch(options), num_workers)
