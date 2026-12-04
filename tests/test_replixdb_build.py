"""End-to-end test of sources/replixdb/build.py on a synthetic release (temporary directory).

plan -> scatter -> pack (overlapping splits at once) -> finalize -> check; then the same build with another task split
must give identical files, every shard holds K = N // B samples with the N mod B dropped, a rerun of plan is a no-op,
a changed plan is refused, and so are non-float32 positions, rung_at_frame outside the temperature ladder, a dimer
without com_r0_nm, h5 shards of different release versions and a forcefield not in simulation_cfgs; simulations.json
maps every simulation_id to its system, simulation configuration and COM restraint radius.
--tilt: tilt_mask keeps every coldest-rung frame and rho^(-k/(K-1)) of rung k's, evenly spaced in time, and a tilted
build holds exactly the frames tilt_mask keeps. --max-residues and --forcefield: a subset build reads only the h5
shards it needs and is named for its filter.
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")  # the preprocessing extra

from md_dataloaders.format.ragged_array import load_ragged_array_shards  # noqa: E402
from md_dataloaders.simulation_cfgs import ENERGY_CFGS, SIMULATION_CFGS  # noqa: E402
from md_dataloaders.sources.replixdb import load_replixdb_dataset  # noqa: E402
from md_dataloaders.sources.replixdb import simulation_cfg  # noqa: E402
from md_dataloaders.sources.replixdb.build import tilt_mask  # noqa: E402
from md_dataloaders.sources.replixdb.relabel import relabel  # noqa: E402
from md_dataloaders.sources.simulations import load_simulations  # noqa: E402

SRC = str(Path(__file__).parents[1] / "src")
SCRIPT = [sys.executable, "-m", "md_dataloaders.sources.replixdb.build"]
ENV = {**os.environ, "PYTHONPATH": SRC}  # the steps run as the user runs them: python -m, in their own process


def run(*args, ok=True):
    r = subprocess.run(SCRIPT + [str(x) for x in args], capture_output=True, text=True, env=ENV)
    assert (r.returncode == 0) == ok, (args, r.stdout, r.stderr)
    return r.stdout + r.stderr


def cfg_of_row(simulation_id):
    """The index.csv forcefield of a synthetic simulation: alternating between ReplixDB's two."""
    return ("ff14sbonlysc", "gb99dms")[simulation_id % 2]


SHARD_RESIDUE = "AC"  # a synthetic system's first residue names its h5 shard


def system_name(sh, k):
    """Synthetic system ``k`` of h5 shard ``sh``, a well-formed ReplixDB name (k = 2: a dimer)."""
    first = SHARD_RESIDUE[sh]
    return f"H-{first}-OH_H-W-OH" if k == 2 else f"H-{first}{'DE'[k]}-OH"


def make_release(root, rng):
    rows, sid = [], 0
    for sh in range(2):
        shard = f"trajectories/remd/small/ff/ff_{sh:04d}.h5"
        (root / shard).parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(root / shard, "w") as h:
            h.attrs.update(format_version=5, simulation_version=1, stats_version=1, layout="test")
            for k in range(3):
                n_atoms, n_rep, n_frames = int(rng.integers(20, 120)), 4, 5
                g = h.create_group(system_name(sh, k))
                if k == 2:
                    g["com_r0_nm"] = np.float64(2.5 + sh / 10)
                g["positions"] = rng.normal(size=(n_rep, n_frames, n_atoms, 3)).astype(np.float32)
                g["rung_at_frame"] = rng.integers(0, n_rep, (n_rep, n_frames)).astype(np.int8)
                g["time_fs"] = rng.random((n_rep, n_frames)) * 1e6
                g["temperatures"] = np.geomspace(300, 1000, n_rep).astype(np.float32)
                rows.append(dict(simulation_id=sid, forcefield=cfg_of_row(sid), system=g.name[1:], shard=shard))
                sid += 1
    with open(root / "trajectories/remd/small/index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["simulation_id", "forcefield", "system", "shard"])
        w.writeheader()
        w.writerows(rows)


def test_simulation_cfg_long_protocol():
    """Systems over 24 amino acids (over all chains) ran the long protocol: their own configuration, same potential."""
    short, long = "Ac-" + "A" * 24 + "-NH2", "Ac-" + "A" * 25 + "-NH2"
    dimer = "Ac-" + "A" * 12 + "-NH2_Ac-" + "G" * 13 + "-NH2"
    assert [simulation_cfg("gb99dms", s) for s in (short, long, dimer)] == [
        "replixdb-gb99dms-short", "replixdb-gb99dms-long", "replixdb-gb99dms-long"
    ]  # fmt: skip
    assert simulation_cfg("ff14sbonlysc", long) == "replixdb-ff14sbonlysc-long"
    # 0 ManyPeptidesMD, 1 / 2 ReplixDB short, 3 / 4 ReplixDB long
    assert SIMULATION_CFGS == (
        "manypeptides", "replixdb-ff14sbonlysc-short", "replixdb-gb99dms-short", "replixdb-ff14sbonlysc-long",
        "replixdb-gb99dms-long",
    )  # fmt: skip
    for ff in ("ff14sbonlysc", "gb99dms"):
        assert ENERGY_CFGS[f"replixdb-{ff}-long"] == ENERGY_CFGS[f"replixdb-{ff}-short"]


def test_relabel_renames_old_builds_in_place(tmp_path):
    """A build finalized with bare forcefield names gets the current ones in plan.json and simulations.json."""
    long = "Ac-" + "A" * 25 + "-NH2"
    old = [("H-G-OH", "gb99dms"), (long, "ff14sbonlysc")]
    plan = {"simulations": [dict(simulation_id=i, group=sys_, simulation_cfg=ff) for i, (sys_, ff) in enumerate(old)]}
    sims = {"simulations": [dict(simulation_id=i, sequence=sys_, simulation_cfg=ff) for i, (sys_, ff) in enumerate(old)]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "simulations.json").write_text(json.dumps(sims))
    assert relabel(tmp_path) == 4 and relabel(tmp_path) == 0  # idempotent
    for name in ("plan.json", "simulations.json"):
        cfgs = [s["simulation_cfg"] for s in json.loads((tmp_path / name).read_text())["simulations"]]
        assert cfgs == ["replixdb-gb99dms-short", "replixdb-ff14sbonlysc-long"]


def test_tilt_mask():
    rng, K, F, rho = np.random.default_rng(0), 12, 1000, 8.0
    rung = np.stack([rng.permutation(K) for _ in range(F)], axis=1)  # (n_rep, F): each frame a permutation of rungs
    keep = tilt_mask(rung, K, rho, 42, 7)
    assert np.array_equal(keep, tilt_mask(rung, K, rho, 42, 7))
    assert not np.array_equal(keep, tilt_mask(rung, K, rho, 42, 8))
    for k in range(K):
        f = np.nonzero(rung == k)[1]  # rung k's frames in time order (one per frame)
        kept = np.sort(f[keep[rung == k]])
        p = rho ** (-k / (K - 1))
        assert abs(len(kept) - p * F) <= 1, (k, len(kept), p * F)
        gaps = np.diff(kept)
        assert gaps.min() >= np.floor(1 / p), (k, gaps.min())
        assert gaps.max() <= np.ceil(1 / p), (k, gaps.max())
    assert keep[rung == 0].all()
    assert np.array_equal(tilt_mask(rung, K, None, 42, 7), np.ones_like(keep))
    assert np.array_equal(tilt_mask(rung, K, float("inf"), 42, 7), rung == 0)  # inf: the coldest rung only
    print(
        f"tilt_mask: rho {rho}, {K} rungs x {F} frames: counts p_k F within 1, gaps floor/ceil(1/p_k), "
        f"kept {keep.mean():.3f}"
    )


def build(tmp, name, tasks, pack_splits, burn_in=0, extra=()):
    work, out = tmp / f"work-{name}", tmp / f"out-{name}"
    # burn-in 0: 120 samples, 133680 bytes of positions: 13 buckets of 9 samples, 3 dropped
    plan = [
        "plan",
        tmp / "rel",
        "small",
        work,
        "--tasks",
        tasks,
        "--bucket-gb",
        0.000011,
        "--burn-in",
        burn_in,
        *(extra if "--tilt" in extra else ["--tilt", 1, *extra]),  # tilt 1: every frame, unless the test tilts
    ]
    print(run(*plan).strip())
    for t in range(tasks):
        run("scatter", work, "--task", t)
    procs = [
        subprocess.Popen(
            SCRIPT + ["pack", str(work), str(out), "--task", s, "--cleanup"], stdout=subprocess.DEVNULL, env=ENV
        )
        for s in pack_splits
    ]
    assert all(p.wait() == 0 for p in procs)
    print(run("finalize", work, out).strip())
    print(run("check", work, out, "--n", 300).strip().splitlines()[-1])
    return plan, work, out


def test_build(tmp_path):
    """One scenario: each step builds on the release and the builds before it."""
    tmp = tmp_path
    make_release(tmp / "rel", np.random.default_rng(1))
    plan, work_a, out_a = build(tmp, "a", 3, ["0/1", "0/2", "1/3"])
    _, _, out_b = build(tmp, "b", 1, ["0/1"])
    files = sorted(f.name for f in out_a.glob("*.npz"))
    assert files
    assert files == sorted(f.name for f in out_b.glob("*.npz"))
    for f in files:
        assert (out_a / f).read_bytes() == (out_b / f).read_bytes(), f
    print(f"task split independent: {len(files)} npz shards byte-identical")
    p = json.loads((work_a / "plan.json").read_text())
    k, b = p["samples_per_shard"], p["n_buckets"]
    assert (b, k, len(p["drop_positions"])) == (13, 9, 3), (b, k)
    seen = set()
    for f in files:
        with np.load(out_a / f) as z:
            assert len(z["frame_offsets"]) == k + 1, f
            seen |= set(zip(z["simulation_id"].tolist(), z["replica"].tolist(), z["frame"].tolist(), strict=False))
    assert len(seen) == k * b
    with open(out_a / "manifest.csv") as fh:
        assert [int(r["n_samples"]) for r in csv.DictReader(fh)] == [k] * b
    print(f"{b} shards of exactly {k} distinct samples, {len(p['drop_positions'])} dropped")
    meta = load_simulations(load_ragged_array_shards(out_a))
    systems = {s["simulation_id"]: s["group"] for s in p["simulations"]}
    assert all(meta.sequences[meta.seq_index(sid)] == systems[sid] for sid, _, _ in seen)
    radii = {sid: None if np.isnan(meta.com_r0[sid]) else float(meta.com_r0[sid]) for sid in systems}
    expected = {sid: 2.5 + SHARD_RESIDUE.index(sys_[2]) / 10 if "_" in sys_ else None for sid, sys_ in systems.items()}
    assert radii == expected, radii
    assert meta.record == {"release_versions": {"format_version": 5, "simulation_version": 1, "stats_version": 1}}
    cfgs = {sid: SIMULATION_CFGS[meta.sim_to_cfg[sid]] for sid in systems}
    assert cfgs == {sid: f"replixdb-{cfg_of_row(sid)}-short" for sid in systems}
    print(
        f"simulations.json: {len(meta.sequences)} sequences, every sample's simulation_id maps to its system, "
        f"configuration and radius {radii}, {meta.record}"
    )
    # burn-in 0.25 of 5 frames: frame 0 dropped -> 1, 2, 3, 4 (4 of 5): 96 samples
    _, work_c, out_c = build(tmp, "c", 2, ["0/1"], burn_in=0.25)
    p_c = json.loads((work_c / "plan.json").read_text())
    assert p_c["total_samples"] == 96, p_c["total_samples"]
    assert p_c["build_id"] != p["build_id"]
    frames = set()
    for f in out_c.glob("*.npz"):
        with np.load(f) as z:
            frames |= set(z["frame"].tolist())
    assert frames == {1, 2, 3, 4}, frames
    print("burn-in 0.25: frame 0 of every replica dropped, kept frames", sorted(frames))
    # --tilt 4: the build holds exactly tilt_mask's samples (rung_at_frame after burn-in 0)
    _, work_t, out_t = build(tmp, "t", 2, ["0/1"], extra=["--tilt", 4])
    p_t = json.loads((work_t / "plan.json").read_text())
    want = set()
    for sim in p_t["simulations"]:
        with h5py.File(tmp / "rel" / sim["h5_shard"]) as h:
            g = h[sim["group"]]
            m = tilt_mask(g["rung_at_frame"][:], len(g["temperatures"]), 4.0, p_t["seed"], sim["simulation_id"])
        want |= {(sim["simulation_id"], r, f) for r, f in zip(*np.nonzero(m), strict=False)}
    got = set()
    for f in out_t.glob("*.npz"):
        with np.load(f) as z:
            got |= set(zip(z["simulation_id"].tolist(), z["replica"].tolist(), z["frame"].tolist(), strict=False))
    assert p_t["total_samples"] == len(want) < 120
    assert got <= want
    assert len(got) == len(want) - len(p_t["drop_positions"])
    print(f"--tilt 4: {len(want)} of 120 samples planned, the build holds exactly tilt_mask's frames")
    assert "unchanged" in run(*plan)
    changed = list(plan) + ["--bucket-gb", 0.00002]
    assert "differs" in run(*changed, ok=False)
    print("plan rerun: unchanged; changed plan: refused")
    h5 = tmp / "rel/trajectories/remd/small/ff/ff_0000.h5"
    for field, bad, msg in [
        ("positions", lambda x: x.astype(np.float64), "not float32"),
        ("rung_at_frame", lambda x: np.where(x == 0, -1, x), "rung_at_frame"),
    ]:
        with h5py.File(h5, "a") as h:
            good = h[system_name(0, 0)][field][:]
            del h[system_name(0, 0)][field]
            h[system_name(0, 0)][field] = bad(good)
        assert msg in run("plan", tmp / "rel", "small", tmp / f"work-bad-{field}", ok=False), field
        with h5py.File(h5, "a") as h:
            del h[system_name(0, 0)][field]
            h[system_name(0, 0)][field] = good
    print("plan refuses float64 positions and out-of-range rungs")
    with h5py.File(h5, "a") as h:
        r0 = h[system_name(0, 2)]["com_r0_nm"][()]
        del h[system_name(0, 2)]["com_r0_nm"]
    assert "a dimer without com_r0_nm" in run("plan", tmp / "rel", "small", tmp / "work-bad-com", ok=False)
    with h5py.File(h5, "a") as h:
        h[system_name(0, 2)]["com_r0_nm"] = np.float64(4.5)  # past ATTRIBUTE_RANGES.com_r0_max_nm
    assert "exceed the source's constants" in run("plan", tmp / "rel", "small", tmp / "work-big-com", ok=False)
    with h5py.File(h5, "a") as h:
        del h[system_name(0, 2)]["com_r0_nm"]
        h[system_name(0, 2)]["com_r0_nm"] = r0
        h.attrs["format_version"] = 4
    assert "different releases" in run("plan", tmp / "rel", "small", tmp / "work-bad-versions", ok=False)
    with h5py.File(h5, "a") as h:
        h.attrs["format_version"] = 5
    print("plan refuses a dimer without com_r0_nm and h5 shards of different release versions")
    index = tmp / "rel/trajectories/remd/small/index.csv"
    good = index.read_text()
    index.write_text(good.replace("gb99dms", "tip3p"))
    assert "['replixdb-tip3p-short'] are not in" in run("plan", tmp / "rel", "small", tmp / "work-bad-cfg", ok=False)
    index.write_text(good)
    print("plan refuses a forcefield not in simulation_cfgs")
    with np.load(out_a / files[0]) as z:
        print(files[0], {k: (z[k].shape, str(z[k].dtype)) for k in z.files})


# residues: 1, 2, 2 (a 1 + 1 dimer), 4; one h5 shard per size, as the release groups them
SIZED = {"01mer": ["H-G-OH"], "02mer": ["Ac-AK-NH2"], "01x01mer": ["H-A-NHMe_Ac-W-OH"], "04mer": ["H-ACDE-OH"]}


def make_sized_release(root, rng):
    rows = []
    for size, systems in SIZED.items():
        for ff in ("ff14sbonlysc", "gb99dms"):
            shard = f"trajectories/remd/small/{size}/{ff}_{size}_0000.h5"
            (root / shard).parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(root / shard, "w") as h:
                h.attrs.update(format_version=5, simulation_version=1, stats_version=1)
                for system in systems:
                    g = h.create_group(system)
                    if "_" in system:
                        g["com_r0_nm"] = np.float64(2.5)
                    g["positions"] = rng.normal(size=(2, 6, 10 + len(system), 3)).astype(np.float32)
                    g["rung_at_frame"] = np.tile(np.arange(2)[:, None], (1, 6)).astype(np.int8)
                    g["temperatures"] = np.array([300, 400], np.float32)
                    rows.append(dict(simulation_id=len(rows), forcefield=ff, system=system, shard=shard))
    with open(root / "trajectories/remd/small/index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["simulation_id", "forcefield", "system", "shard"])
        w.writeheader()
        w.writerows(rows)


def test_run_builds_a_subset_named_for_its_filter(tmp_path):
    """``run --max-residues 2``: only the systems of at most two amino acids, from only their h5 shards, in a build
    whose name says so; ``--forcefield`` likewise. Neither loads under the full dataset's name."""
    rel, builds = tmp_path / "rel", tmp_path / "builds"
    make_sized_release(rel, np.random.default_rng(0))
    for path in (rel / "trajectories/remd/small/04mer").iterdir():
        path.write_bytes(b"not an h5 file")  # never opened: the filter drops its systems before any header is read
    common = ["--tilt", 1, "--burn-in", 0, "--workers", 2, "--bucket-gb", 0.000002, "--check-n", 40]
    out = run("run", rel, "small", builds, "--max-residues", 2, *common)
    name = "replixdb-remd-small-burn0-tilt1-max2res-frames"
    assert f"{builds / name}: built" in out
    shards = load_replixdb_dataset(builds, name)
    assert shards.build_params == {
        "set": "small", "burn_in": 0.0, "tilt": 1.0, "seed": 42, "forcefield": None, "max_residues": 2,
    }  # fmt: skip
    assert load_simulations(shards).sequences == ("Ac-AK-NH2", "H-A-NHMe_Ac-W-OH", "H-G-OH")
    assert "already built" in run("run", rel, "small", builds, "--max-residues", 2, *common)
    (builds / name).rename(builds / "replixdb-remd-small-burn0-tilt1-frames")
    with pytest.raises(ValueError, match="max_residues"):
        load_replixdb_dataset(builds, "replixdb-remd-small-burn0-tilt1-frames")

    run("run", rel, "small", builds, "--max-residues", 2, "--forcefield", "gb99dms", *common)
    one = load_replixdb_dataset(builds, "replixdb-remd-small-burn0-tilt1-gb99dms-max2res-frames")
    assert one.build_params["forcefield"] == ["gb99dms"]
    simulations = load_simulations(one)
    assert {SIMULATION_CFGS[c] for c in simulations.sim_to_cfg[simulations.sim_to_seq >= 0]} == {"replixdb-gb99dms-short"}
    assert load_ragged_array_shards(builds / "replixdb-remd-small-burn0-tilt1-gb99dms-max2res-frames").build_id != (
        shards.build_id
    )
    assert "no simulations" in run("plan", rel, "small", tmp_path / "w", "--max-residues", 0, ok=False)
