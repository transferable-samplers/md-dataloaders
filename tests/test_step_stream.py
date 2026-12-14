"""Step-keyed stream over one build's ragged-array shards (a mix of one source).

Covers worker invariance (in-process and Grain), resume, coverage and the hook contract.
"""

import itertools

import numpy as np
import pytest

from md_dataloaders.format.ragged_array import load_ragged_array_shards
from md_dataloaders.simulation_cfgs import SIMULATION_CFGS
from md_dataloaders.sources.simulations import load_simulations
from md_dataloaders.streams.mixed_step_stream import LocalMixedStepStream, MixedStepSpec
from md_dataloaders.streams.step_stream import StepSpec, epoch_shard_order, step_fingerprint, stream_shards
from md_dataloaders.testing import (
    SEQUENCES,
    cfg_of,
    com_r0_of,
    ragged_batch,
    toy_batch,
    toy_transform,
    write_ragged_array_dir,
)

NUM_SHARDS, K, STREAMS, BATCH = 10, 5, 4, 8  # sub = 2; 2 shards x 5 samples per stream per epoch: 5 steps per epoch
STEPS_PER_EPOCH = (NUM_SHARDS // STREAMS) * K // (BATCH // STREAMS)


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    d = tmp_path_factory.mktemp("ragged")
    write_ragged_array_dir(d, NUM_SHARDS, K)
    return load_ragged_array_shards(d)


def _spec(shards, **kw):
    kw = {"batch_size": BATCH, "num_streams": STREAMS, "seed": 3, "enrich": load_simulations(shards), **kw}
    return StepSpec(shards, **kw)


def _local(spec, start=0, n=3 * STEPS_PER_EPOCH, batch=toy_batch):
    stream = LocalMixedStepStream(MixedStepSpec((spec,)), toy_transform, batch, start)
    try:
        return list(itertools.islice(stream, n))
    finally:
        stream.close()


def _grain(spec, workers, start=0, n=3 * STEPS_PER_EPOCH):
    from md_dataloaders.streams.step_grain import mixed_step_grain_dataset

    it = iter(mixed_step_grain_dataset(MixedStepSpec((spec,)), toy_transform, toy_batch, start, num_workers=workers))
    try:
        return list(itertools.islice(it, n))
    finally:
        it.close()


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


def test_batch_contents(shards):
    batches = _local(_spec(shards), n=2)
    b = batches[0]
    assert b["id"].shape == (BATCH, 2)
    assert b["aux"]["noise"].shape == (BATCH,)
    assert b["aux"]["x0"].shape == (BATCH, 3)
    sid, frame = b["id"].T
    assert np.all(b["aux"]["x0"] == frame[:, None])  # write_ragged_array_dir fills x with the frame
    sequences = load_simulations(shards).sequences
    assert [sequences[i] for i in b["aux"]["seq_idx"]] == [SEQUENCES[s % len(SEQUENCES)] for s in sid]
    want = np.array([0.0 if com_r0_of(s) is None else com_r0_of(s) for s in sid], np.float32)
    np.testing.assert_array_equal(b["aux"]["com_r0_nm"], want)  # 0 without a restraint
    want = [len(SEQUENCES[s % len(SEQUENCES)].split("_")) for s in sid]
    assert (b["aux"]["num_chains"].dtype, b["aux"]["num_chains"].tolist()) == (np.int32, want)
    assert b["aux"]["simulation_cfg_idx"].dtype == np.int16
    assert [SIMULATION_CFGS[i] for i in b["aux"]["simulation_cfg_idx"]] == [cfg_of(s) for s in sid]
    # stream s contributes rows [2s, 2s + 2): one shard each
    assert all(len(set(sid[2 * s : 2 * s + 2])) == 1 for s in range(STREAMS))
    assert len(set(sid[::2])) == STREAMS


@pytest.mark.parametrize("workers", [0, 1, 2, 4])
def test_grain_workers_match_in_process(shards, workers):
    spec = _spec(shards)
    _same(_grain(spec, workers), _local(spec))


def test_resume_matches_uninterrupted(shards):
    spec = _spec(shards)
    full = _local(spec)
    for g in (1, STEPS_PER_EPOCH - 1, STEPS_PER_EPOCH, STEPS_PER_EPOCH + 3):
        _same(_local(spec, g, n=len(full) - g), full[g:])
    _same(_grain(spec, 2, STEPS_PER_EPOCH - 1, n=4), full[STEPS_PER_EPOCH - 1 : STEPS_PER_EPOCH + 3])


def test_epoch_coverage_and_hosts_disjoint(shards):
    seen = []
    for host in range(2):
        spec = _spec(shards, host_index=host, host_count=2, num_streams=STREAMS // 2, batch_size=BATCH // 2)
        ids = np.concatenate([b["id"] for b in _local(spec, n=STEPS_PER_EPOCH)])
        assert len({tuple(i) for i in ids}) == len(ids)  # every sample of the epoch at most once
        seen.append({tuple(i) for i in ids})
    assert not seen[0] & seen[1]
    visited = epoch_shard_order(_spec(shards), 0)[: (NUM_SHARDS // STREAMS) * STREAMS]
    assert seen[0] | seen[1] == {(int(b), f) for b in visited for f in range(K)}


def test_epochs_differ_and_hold_out_rotates(shards):
    spec = _spec(shards)
    held = [set(range(NUM_SHARDS)) - {b for s in range(STREAMS) for b in stream_shards(spec, e, s)} for e in range(4)]
    assert all(len(h) == NUM_SHARDS % STREAMS for h in held)
    assert len({frozenset(h) for h in held}) > 1
    batches = _local(spec, n=2 * STEPS_PER_EPOCH)
    noise = [
        np.concatenate([b["aux"]["noise"] for b in batches[e * STEPS_PER_EPOCH : (e + 1) * STEPS_PER_EPOCH]])
        for e in range(2)
    ]
    assert not np.allclose(noise[0][: len(noise[1])], noise[1])


def test_augmentation_rng_independent_of_layout(shards):
    """A sample's draw depends on (epoch, shard, file) only: the same samples get the same noise under any layout."""

    def noise_by_id(spec):
        out = {}
        for b in _local(spec, n=STEPS_PER_EPOCH * BATCH // spec.batch_size):
            out.update({tuple(i): n for i, n in zip(b["id"].tolist(), b["aux"]["noise"].tolist(), strict=True)})
        return out

    a = noise_by_id(_spec(shards))
    b = noise_by_id(_spec(shards, num_streams=2, batch_size=4))
    common = a.keys() & b.keys()
    assert common
    assert all(a[k] == b[k] for k in common)


def test_hook_contract_enforced(shards):
    with pytest.raises(ValueError, match="changed structure"):
        _local(_spec(shards), n=3 * STEPS_PER_EPOCH, batch=ragged_batch)


def test_without_enrich(shards):
    """No enrich hook: samples are just the decoded shard fields, and the fingerprint has no sequence table."""
    spec = _spec(shards, enrich=None)
    keys = lambda s, rng: {"keys": np.array(sorted(s))}  # noqa: E731
    stream = LocalMixedStepStream(MixedStepSpec((spec,)), keys, lambda ss: {"k": np.stack([s["keys"] for s in ss])})
    try:
        seen = next(stream)["k"][0].tolist()
    finally:
        stream.close()
    assert seen == sorted(["x", "source_idx", *shards.fields])
    assert "ragged_array_simulations" not in step_fingerprint(spec)
    want = load_simulations(shards).fingerprint()["ragged_array_simulations"]
    assert step_fingerprint(_spec(shards))["ragged_array_simulations"] == want


def test_enrich_requires_its_fields(shards):
    with pytest.raises(ValueError, match="simulation_id"):
        _spec(shards, fields=("frame",))
    with pytest.raises(ValueError, match="frame"):
        _spec(shards, fields=("simulation_id", "temperature"))
