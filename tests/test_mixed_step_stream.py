"""Mixed step stream: exact per-batch quotas, worker invariance, resume, and each source walking as it would alone."""

import itertools

import numpy as np
import pytest

from md_dataloaders.format.ragged_array import load_ragged_array_shards
from md_dataloaders.sources.simulations import load_simulations
from md_dataloaders.streams.mixed_step_stream import (
    LocalMixedStepStream,
    MixedStepSpec,
    mixed_step_fingerprint,
    mixed_streams,
)
from md_dataloaders.streams.step_stream import StepSpec
from md_dataloaders.testing import (
    mixed_toy_batch,
    mixed_toy_transform,
    toy_batch,
    toy_transform,
    write_ragged_array_dir,
)

# (shards, samples per shard, streams, batch quota): the sources differ in every one
SOURCES = [(10, 5, 4, 8), (6, 7, 2, 2), (9, 4, 4, 12)]
BATCH = sum(q for *_, q in SOURCES)
STEPS = 12  # several epochs of the small sources


@pytest.fixture(scope="module")
def builds(tmp_path_factory):
    out = []
    for k, (num_shards, per_shard, *_) in enumerate(SOURCES):
        d = tmp_path_factory.mktemp(f"build{k}")
        write_ragged_array_dir(d, num_shards, per_shard, seed=k)
        out.append(load_ragged_array_shards(d))
    return out


def _spec(builds, k, **kw):
    _, _, streams, quota = SOURCES[k]
    kw = {"batch_size": quota, "num_streams": streams, "seed": 3, "source_id": k, **kw}
    return StepSpec(builds[k], enrich=load_simulations(builds[k]), **kw)


def _mix(builds, ks=(0, 1, 2), **kw):
    return MixedStepSpec(tuple(_spec(builds, k, **kw) for k in ks))


def _take(it, n):
    try:
        return list(itertools.islice(it, n))
    finally:
        it.close()


def _local(mix, start=0, n=STEPS):
    return _take(LocalMixedStepStream(mix, mixed_toy_transform, mixed_toy_batch, start), n)


def _grain(mix, workers, start=0, n=STEPS):
    from md_dataloaders.streams.step_grain import mixed_step_grain_dataset

    return _take(iter(mixed_step_grain_dataset(mix, mixed_toy_transform, mixed_toy_batch, start, workers)), n)


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert x.keys() == y.keys()
        for k in x:
            if isinstance(x[k], dict):
                _same([x[k]], [y[k]])
            else:
                assert x[k].dtype == y[k].dtype, k
                assert np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == "f"), k


def test_quotas_exact_in_every_batch(builds):
    mix = _mix(builds)
    assert mix.batch_size == BATCH
    for b in _local(mix):
        assert b["id"].shape == (BATCH, 2)
        assert b["source_idx"].dtype == np.int16
        assert np.bincount(b["source_idx"], minlength=3).tolist() == [q for *_, q in SOURCES]


def test_each_source_walks_as_it_would_alone(builds):
    mixed = _local(_mix(builds))
    for k in range(len(SOURCES)):
        alone = _take(LocalMixedStepStream(_mix(builds, ks=(k,)), toy_transform, toy_batch), STEPS)
        for m, a in zip(mixed, alone, strict=True):
            sel = m["source_idx"] == k
            assert sorted(map(tuple, m["id"][sel])) == sorted(map(tuple, a["id"]))
            order = np.lexsort(m["id"][sel].T[::-1]), np.lexsort(a["id"].T[::-1])
            assert np.array_equal(m["aux"]["noise"][sel][order[0]], a["aux"]["noise"][order[1]])


def test_order_by_stream_fraction(builds):
    mix = _mix(builds)
    assert mixed_streams(mix) == [(0, 0), (1, 0), (2, 0), (0, 1), (2, 1), (0, 2), (1, 1), (2, 2), (0, 3), (2, 3)]
    assert mixed_streams(mix, 0, 2) + mixed_streams(mix, 1, 2) == mixed_streams(mix)
    with pytest.raises(ValueError, match="must divide"):
        mixed_streams(mix, 0, 4)  # source 1 has 2 streams


@pytest.mark.parametrize("workers", [1, 2])
def test_grain_workers_match_in_process(builds, workers):
    _same(_grain(_mix(builds), workers), _local(_mix(builds)))


def test_grain_four_workers(builds):
    mix = _mix(builds, ks=(0, 2))  # both have 4 streams
    _same(_grain(mix, 4), _local(mix))


def test_resume_matches_uninterrupted(builds):
    full = _local(_mix(builds))
    _same(_local(_mix(builds), start=5, n=STEPS - 5), full[5:])
    _same(_grain(_mix(builds), 2, start=5, n=STEPS - 5), full[5:])


def test_spec_validation_and_fingerprint(builds):
    with pytest.raises(ValueError, match="distinct source_id"):
        MixedStepSpec((_spec(builds, 0), _spec(builds, 1, source_id=0)))
    with pytest.raises(ValueError, match="share seed"):
        MixedStepSpec((_spec(builds, 0), _spec(builds, 1, seed=4)))
    with pytest.raises(ValueError, match="at least one"):
        MixedStepSpec(())
    fp = mixed_step_fingerprint(_mix(builds))
    assert fp["mix_num_sources"] == "3"
    assert {k.split("/")[0] for k in fp if "/" in k} == {"source0", "source1", "source2"}
    assert fp != mixed_step_fingerprint(_mix(builds, ks=(0, 2)))
    assert fp["source1/step_batch_size"] == "2"
