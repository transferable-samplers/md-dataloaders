"""End-to-end test of sources/manypeptides/build.py on a synthetic local release (temporary directory).

plan -> scatter -> pack (overlapping splits at once) -> finalize -> check; another task split gives identical files;
every shard holds K = N // B samples with N mod B dropped, from every frame; the constant temperature loads
broadcast; simulations.json maps every simulation to its sequence; a rerun of plan is a no-op, a changed plan is
refused, and so are float64 positions and a misnamed file; ``run`` does every step in one call.
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from md_dataloaders.format.ragged_array import load_ragged_array_shards, make_sample_decoder
from md_dataloaders.simulation_cfgs import SIMULATION_CFGS
from md_dataloaders.sources.manypeptides import DATASET_NAME, load_manypeptides_dataset
from md_dataloaders.sources.simulations import load_simulations

# the Hub's layout, trajectories/train/<n>AA/<first letter>/<sequence>.npz; some compressed, some stored
SEQUENCES = {"2AA": ["AK", "GW"], "3AA": ["ADV", "KLM", "AEP"]}
N_FRAMES = 12


SRC = str(Path(__file__).parents[1] / "src")
SCRIPT = [sys.executable, "-m", "md_dataloaders.sources.manypeptides.build"]
ENV = {**os.environ, "PYTHONPATH": SRC}  # the steps run as the user runs them: python -m, in their own process


def run(*args, ok=True):
    r = subprocess.run(SCRIPT + [str(x) for x in args], capture_output=True, text=True, env=ENV)
    assert (r.returncode == 0) == ok, (args, r.stdout, r.stderr)
    return r.stdout + r.stderr


def npz_path(root, sequence):
    return root / "trajectories/train" / f"{len(sequence)}AA" / sequence[0] / f"{sequence}.npz"


def make_release(root, rng):
    for i, sequence in enumerate(s for group in SEQUENCES.values() for s in group):
        path = npz_path(root, sequence)
        path.parent.mkdir(parents=True, exist_ok=True)
        positions = rng.normal(size=(N_FRAMES, 5 * len(sequence) + i, 3)).astype(np.float32)
        (np.savez_compressed if i % 2 else np.savez)(path, sequence=np.array(sequence), positions=positions)


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    root = tmp_path_factory.mktemp("rel")
    make_release(root, np.random.default_rng(1))
    return root


def build(tmp, release, name, tasks, pack_splits, extra=()):
    work, out = tmp / f"work-{name}", tmp / f"out-{name}"
    plan = ["plan", release, work, "--tasks", tasks, "--bucket-gb", 0.0000015, *extra]
    run(*plan)
    for t in range(tasks):
        run("scatter", work, "--task", t)
    procs = [
        subprocess.Popen(
            SCRIPT + ["pack", str(work), str(out), "--task", s, "--cleanup"], stdout=subprocess.DEVNULL, env=ENV
        )
        for s in pack_splits
    ]
    assert all(p.wait() == 0 for p in procs)
    run("finalize", work, out)
    assert "match the release exactly" in run("check", work, out, "--n", 100)
    return plan, json.loads((work / "plan.json").read_text()), out


def samples_of(out):
    got = []
    for f in sorted(out.glob("*.npz")):
        with np.load(f) as z:
            got += list(zip(z["simulation_id"].tolist(), z["frame"].tolist(), strict=True))
    return got


def test_build(release, tmp_path):
    plan, p, out_a = build(tmp_path, release, "a", 3, ["0/1", "0/2", "1/3"])
    _, _, out_b = build(tmp_path, release, "b", 1, ["0/1"])
    files = sorted(f.name for f in out_a.glob("*.npz"))
    assert files == sorted(f.name for f in out_b.glob("*.npz"))
    for f in files:
        assert (out_a / f).read_bytes() == (out_b / f).read_bytes(), f
    k, b = p["samples_per_shard"], p["n_buckets"]
    assert p["total_samples"] == 5 * N_FRAMES
    assert b > 1
    assert len(p["drop_positions"]) == 5 * N_FRAMES - k * b
    got = samples_of(out_a)
    assert len(set(got)) == len(got) == k * b
    with open(out_a / "manifest.csv") as fh:
        assert [int(r["n_samples"]) for r in csv.DictReader(fh)] == [k] * b
    # simulation ids are the training set's npz files in path order
    paths = sorted(str(f.relative_to(release)) for f in (release / "trajectories/train").rglob("*.npz"))
    assert [s["path"] for s in p["simulations"]] == paths
    assert [s["simulation_id"] for s in p["simulations"]] == list(range(len(paths)))
    # loaded: temperature broadcast, the rest from simulations.json
    shards = load_ragged_array_shards(out_a)
    assert shards.fields == ("simulation_id", "frame", "temperature")
    assert shards.constant_fields == ("temperature",)
    assert shards.build_params == {"seed": 42}
    arrays = shards.load(0)
    assert arrays["temperature"].shape == (k,)
    decode = make_sample_decoder(shards.fields)
    meta = load_simulations(shards)
    for i in range(k):
        s = meta(decode(arrays, i))
        attributes = s["attributes"]
        assert (attributes["temperature"].dtype, float(attributes["temperature"])) == (np.float32, 310.0)
        cfg = attributes["simulation_cfg_idx"]
        assert (cfg.dtype, int(cfg), SIMULATION_CFGS[int(cfg)]) == (np.int16, 0, "manypeptides")
        assert (float(attributes["com_r0_nm"]), int(attributes["num_chains"])) == (0.0, 1)  # monomers
        sim = p["simulations"][int(s["simulation_id"])]
        assert s["sequence"] == sim["sequence"]
        assert (attributes["frame"].dtype, int(attributes["frame"])) == (np.int32, int(s["frame"]))
        with np.load(release / sim["path"]) as z:
            assert np.array_equal(s["x"], z["positions"][int(s["frame"])])
    assert "unchanged" in run(*plan)
    assert "differs" in run(*plan, "--bucket-gb", 0.000002, ok=False)


def test_plan_refuses_bad_files(tmp_path):
    rel = tmp_path / "rel"
    make_release(rel, np.random.default_rng(2))
    path = npz_path(rel, "AK")
    np.savez(path, sequence=np.array("AK"), positions=np.zeros((4, 10, 3)))
    assert "not float32" in run("plan", rel, tmp_path / "w1", ok=False)
    np.savez(path, sequence=np.array("KA"), positions=np.zeros((4, 10, 3), np.float32))
    assert "file name" in run("plan", rel, tmp_path / "w2", ok=False)


def test_dataset_name(release, tmp_path):
    with pytest.raises(FileNotFoundError, match="no dataset"):
        load_manypeptides_dataset(tmp_path)
    with pytest.raises(ValueError, match="one build"):
        load_manypeptides_dataset(tmp_path, "manypeptides-stride10-frames")
    _, _, out = build(tmp_path, release, "n", 1, ["0/1"])
    out.rename(tmp_path / DATASET_NAME)
    assert load_manypeptides_dataset(tmp_path).build_params == {"seed": 42}


def test_run_builds_in_one_call_and_is_idempotent(release, tmp_path):
    """``run``: every step into DST/<dataset name>, the same shards as the steps one by one; a rerun does nothing."""
    _, _, by_steps = build(tmp_path, release, "s", 2, ["0/1"])
    out = run("run", release, tmp_path / "builds", "--workers", 2, "--bucket-gb", 0.0000015, "--check-n", 50)
    built = tmp_path / "builds" / DATASET_NAME
    assert f"{built}: built" in out
    assert sorted(f.name for f in built.iterdir()) == sorted(f.name for f in by_steps.iterdir())
    for f in built.glob("*.npz"):
        assert f.read_bytes() == (by_steps / f.name).read_bytes(), f.name
    assert not (tmp_path / "builds" / f".{DATASET_NAME}.work").exists()  # the scratch copy is removed
    assert load_manypeptides_dataset(tmp_path / "builds").build_params == {"seed": 42}
    assert "already built" in run("run", release, tmp_path / "builds", "--workers", 2)
    (tmp_path / "other" / DATASET_NAME).mkdir(parents=True)
    (tmp_path / "other" / DATASET_NAME / "00000.npz").write_bytes(b"")
    assert "is not empty" in run("run", release, tmp_path / "other", "--workers", 2, ok=False)
