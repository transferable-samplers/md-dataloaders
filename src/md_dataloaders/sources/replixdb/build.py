"""Pack one set (small / medium / large) of ReplixDB into a build of shuffled, equal-size npz shards.

The steps, the shard layout and the determinism are :mod:`md_dataloaders.sources.packing`'s; this is what is
ReplixDB's own. Run it as a module::

    python -m md_dataloaders.sources.replixdb.build run ROOT SET DST [--max-residues N] [--workers W] ...

``ROOT`` is the release: ``hf://datasets/transferable-samplers/ReplixDB`` (:data:`HUB_ROOT`) or a local copy holding
``trajectories/<set>/index.csv`` or ``trajectories/remd/<set>/index.csv``. The release's h5 shards hold, per
simulation (an ``index.csv`` row: ``simulation_id``, ``forcefield``, ``system``, ``shard``), ``positions``
``(replicas, frames, atoms, 3)`` float32 nm, ``rung_at_frame`` ``(replicas, frames)``, its ``temperatures`` ladder and,
for a dimer (a system with ``_``), ``com_r0_nm``. Every h5 shard must carry the same ``*_version`` file attributes.

Which frames are samples (all recorded in ``build_params``, and in the build's name):

- ``--burn-in F`` (default 0.1): the first ``floor(F * n_frames)`` frames of every replica are dropped.
- ``--tilt RHO`` (default 8; 1 keeps every frame): the coldest rung keeps every frame and rung ``k`` of a
  simulation's ``K``-rung ladder keeps the fraction ``p_k = RHO^(-k / (K - 1))``, so the hottest keeps ``1 / RHO``.
  ``inf`` keeps the coldest rung only: no sample above the target temperature. On
  the (geometric) ladders this is ``w(T) = (T_min / T)^alpha`` with ``alpha = ln RHO / ln(T_max / T_min)``. Thinned in
  time, not at random: a rung's frames (after burn-in; whichever replica held the rung at each frame) in time order
  ``j`` are kept where ``floor(j p_k + u) > floor((j - 1) p_k + u)``, with phase ``u ~ U[0, 1)`` from
  ``(seed, simulation_id, rung)``.
- ``--forcefield FF`` (repeatable): only the simulations of these force fields.
- ``--max-residues N``: only the systems of at most ``N`` amino acids over all their chains. The release's h5 shards
  are grouped by size, so only the ones needed are read.

A simulation's configuration (``simulations.json``) is ``replixdb-<index.csv forcefield>-<protocol>``
(:func:`md_dataloaders.sources.replixdb.simulation_cfg`): systems of more than 24 amino acids ran the ``long``
protocol, twice as long with frames saved half as often, so the same ``frame`` index is twice the simulated time;
the others the ``short`` one.

Per sample a shard holds ``simulation_id`` (int32, the ``index.csv`` id), ``replica`` (int16) and ``frame`` (int32):
the sample is the h5 group's ``positions[replica, frame]`` exactly; and ``temperature`` (float32, K):
``temperatures[rung_at_frame[replica, frame]]``.
"""

import argparse
import csv
import json
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import h5py
import numpy as np

from md_dataloaders.simulation_cfgs import SIMULATION_CFGS
from md_dataloaders.sources import packing
from md_dataloaders.sources.packing import FIRST_FREE_TAG, SEED, Packing
from md_dataloaders.sources.replixdb import (
    ATTRIBUTE_RANGES,
    CHAIN_SEPARATOR,
    SET_SIZES,
    dataset_name,
    num_residues,
    simulation_cfg,
)

HUB_ROOT = "hf://datasets/transferable-samplers/ReplixDB"
META = np.dtype(
    [("simulation_id", "<i4"), ("replica", "<i2"), ("frame", "<i4"), ("temperature", "<f4"), ("n_atoms", "<i4")]
)
FIELDS = ("simulation_id", "replica", "frame", "temperature")
SETS = ("small", "medium", "large")
TILT_TAG = FIRST_FREE_TAG
BUILD_PARAMS = ("set", "burn_in", "tilt", "seed", "forcefield", "max_residues")


def open_h5(root, path, revision, download_dir):
    """A release h5 shard: local, or downloaded from the Hub into ``download_dir``."""
    return h5py.File(packing.local_file(root, path, revision, download_dir), "r")


def alt_h5_shard(h5_shard):
    """The shard's path in the other layout: ``trajectories/<set>/`` (local export) / ``trajectories/remd/<set>/``."""
    return (
        h5_shard.replace("trajectories/remd/", "trajectories/", 1)
        if "/remd/" in h5_shard
        else h5_shard.replace("trajectories/", "trajectories/remd/", 1)
    )


def first_frame(n_frames, burn_in):
    """The first kept frame: the leading floor(burn_in * n_frames) frames of every replica are dropped (the same cut
    for all replicas of a simulation; frame indices stay the h5's)."""
    return int(burn_in * n_frames)


def read_h5_shard(root, revision, path, groups, download_dir):
    """The shard's *_version file attributes and, per group: positions shape and dtype, rung_at_frame, ladder length,
    com_r0_nm (None without one)."""
    with open_h5(root, path, revision, download_dir) as h:
        versions = {k: int(v) for k, v in h.attrs.items() if k.endswith("_version")}
        return versions, {
            g: (
                h[g]["positions"].shape,
                str(h[g]["positions"].dtype),
                h[g]["rung_at_frame"][:],
                len(h[g]["temperatures"]),
                float(h[g]["com_r0_nm"][()]) if "com_r0_nm" in h[g] else None,
            )
            for g in groups
        }


def tilt_mask(rung, n_temps, rho, seed, simulation_id):
    """(n_rep, F) bool, the samples --tilt RHO keeps of rung_at_frame's kept frames (rung: (n_rep, F) after burn-in;
    rho None: all). Rung k keeps p_k = rho^(-k / (n_temps - 1)) of its frames, evenly spaced in time with a
    random phase per (seed, simulation_id, rung): its j-th frame in time order is kept where
    floor(j p_k + u_k) > floor((j - 1) p_k + u_k)."""
    if rho is None:
        return np.ones(rung.shape, bool)
    rung = np.asarray(rung, np.int64)
    p = rho ** (-np.arange(n_temps) / max(n_temps - 1, 1))
    u = np.random.default_rng([seed, TILT_TAG, simulation_id]).random(n_temps)
    flat = rung.T.reshape(-1)  # frame-major: a stable sort by rung leaves each rung's frames in time order
    order = np.argsort(flat, kind="stable")
    starts = np.concatenate([[0], np.cumsum(np.bincount(flat, minlength=n_temps))])
    r = flat[order]
    j = np.arange(len(flat)) - starts[r]
    keep = np.empty(len(flat), bool)
    keep[order] = (p[r] >= 1) | (np.floor(j * p[r] + u[r]) > np.floor((j - 1) * p[r] + u[r]))  # p = 1: all, exactly
    return keep.reshape(rung.shape[::-1]).T


def forcefields(a):
    """The force fields ``--forcefield`` keeps, sorted; None: all."""
    return sorted(set(a.forcefield)) if a.forcefield else None


def release_rows(a):
    """(root, revision, the set's index.csv rows with ``path``: each one's h5 shard as found in the release)."""
    if packing.is_hub(a.root):
        root = a.root.rstrip("/")
        revision, files = packing.hub_files(root, a.revision, "trajectories")
        files = set(files)
        candidates = [f"{t}/{a.set}/index.csv" for t in ("trajectories", "trajectories/remd")]
        idx = next((c for c in candidates if c in files), None)
        if idx is None:
            sys.exit(f"no index.csv for set {a.set} in {packing.repo_of(root)}@{revision} trajectories[/remd]")
        rows = list(csv.DictReader(packing.local_file(root, idx, revision, a.download_dir).read_text().splitlines()))

        def resolve(h5_shard):
            for c in (h5_shard, alt_h5_shard(h5_shard)):
                if c in files:
                    return c
            raise FileNotFoundError(f"{packing.repo_of(root)}@{revision}: {h5_shard}")
    else:
        root, revision = Path(a.root).resolve(), None
        candidates = [root / t / a.set / "index.csv" for t in ("trajectories", "trajectories/remd")]
        idx = next((c for c in candidates if c.exists()), None)
        if idx is None:
            sys.exit(f"no index.csv for set {a.set} under {root}/trajectories[/remd]")
        with open(idx) as f:
            rows = list(csv.DictReader(f))

        def resolve(h5_shard):
            for c in (h5_shard, alt_h5_shard(h5_shard)):
                if (root / c).exists():
                    return c
            raise FileNotFoundError(root / h5_shard)

    kept = forcefields(a)
    rows = [
        r
        for r in rows
        if (kept is None or r["forcefield"] in kept)
        and (a.max_residues is None or num_residues(r["system"]) <= a.max_residues)
    ]
    for r in rows:
        r["path"] = resolve(r["shard"])
    return root, revision, rows


def plan(a):
    """ReplixDB's part of the plan: the set's simulations after the filters, with their kept sample counts."""
    root, revision, rows = release_rows(a)
    if not rows:
        sys.exit("no simulations")
    if unknown := sorted({simulation_cfg(r["forcefield"], r["system"]) for r in rows} - set(SIMULATION_CFGS)):
        sys.exit(f"configurations {unknown} are not in md_dataloaders.simulation_cfgs.SIMULATION_CFGS: append them")
    rows.sort(key=lambda r: int(r["simulation_id"]))
    groups = {}
    for r in rows:
        groups.setdefault(r["path"], []).append(r["system"])
    t0 = time.time()
    jobs = [(str(root), revision, sh, g, a.download_dir) for sh, g in groups.items()]
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as ex:
        heads = dict(zip(groups, ex.map(read_h5_shard, *zip(*jobs, strict=True)), strict=True))
    print(f"plan: headers of {len(groups)} h5 shards in {time.time() - t0:.0f} s")
    versions = {json.dumps(v, sort_keys=True) for v, _ in heads.values()}
    if len(versions) != 1:
        sys.exit(f"the h5 shards are from different releases (*_version attributes): {sorted(versions)}")
    release_versions = json.loads(versions.pop())
    if a.tilt is not None and not a.tilt >= 1:
        sys.exit(f"--tilt {a.tilt}: the coldest/hottest keep ratio must be >= 1")
    sims, untilted = [], 0
    for r in rows:
        path = r["path"]
        shape, dtype, rung, n_temps, com_r0 = heads[path][1][r["system"]]
        if (CHAIN_SEPARATOR in r["system"]) != (com_r0 is not None):  # a dimer's name joins its two chains
            sys.exit(
                f"{path}:{r['system']}: "
                + (
                    "a dimer without com_r0_nm (the COM restraint radius; export "
                    f"format 5 has it, these h5 shards are {release_versions})"
                    if com_r0 is None
                    else f"a monomer with com_r0_nm {com_r0}"
                )
            )
        n_rep, n_frames, n_atoms, _ = shape
        ranges, sizes = ATTRIBUTE_RANGES, SET_SIZES.get(a.set)
        if (
            n_frames - 1 > ranges.frame_max
            or (com_r0 is not None and com_r0 > ranges.com_r0_max_nm)
            or (sizes is not None and (n_atoms > sizes.max_atoms or num_residues(r["system"]) > sizes.max_residues))
        ):
            sys.exit(
                f"{path}:{r['system']}: {n_frames} frames, com_r0_nm {com_r0}, {n_atoms} atoms exceed the source's "
                f"constants (md_dataloaders.sources.replixdb: {ranges}, {a.set}: {sizes}): raise them"
            )
        if n_rep == 0 or n_frames == 0:  # also: rung.min() below would raise on an empty array
            sys.exit(f"{path}:{r['system']}: positions {shape} have no frames")
        if dtype != "float32":  # scatter writes the raw bytes, pack reads them as float32
            sys.exit(f"{path}:{r['system']}: positions are {dtype}, not float32")
        if rung.shape != (n_rep, n_frames) or rung.min() < 0 or rung.max() >= n_temps:
            sys.exit(
                f"{path}:{r['system']}: rung_at_frame {rung.shape} in [{rung.min()}, {rung.max()}] is not "
                f"({n_rep}, {n_frames}) in [0, {n_temps})"
            )  # temps[rung] would wrap or fail silently
        start = first_frame(n_frames, a.burn_in)
        if start >= n_frames:
            sys.exit(f"{path}:{r['system']}: no frames left of {n_frames} after --burn-in {a.burn_in}")
        n = int(tilt_mask(rung[:, start:], n_temps, a.tilt, SEED, int(r["simulation_id"])).sum())
        untilted += n_rep * (n_frames - start) * n_atoms
        sims.append(
            dict(
                simulation_id=int(r["simulation_id"]),
                h5_shard=path,
                group=r["system"],
                simulation_cfg=simulation_cfg(r["forcefield"], r["system"]),
                n_replicas=n_rep,
                n_frames=n_frames,
                n_atoms=n_atoms,
                com_r0_nm=com_r0,
                samples=n,
                atoms=n * n_atoms,
            )
        )
    kept = sum(s["atoms"] for s in sims)
    return dict(
        root=str(root),
        revision=revision,
        set=a.set,
        burn_in=a.burn_in,
        tilt=a.tilt,
        forcefield=forcefields(a),
        max_residues=a.max_residues,
        release_versions=release_versions,
        simulations=sims,
        note=f"; --tilt {a.tilt} keeps {kept / untilted:.3f} of {untilted} atoms" if a.tilt is not None else "",
    )


def read(p, local, sims) -> Iterator[tuple[dict, np.ndarray, np.ndarray]]:
    """Each of an h5 shard's simulations with its kept samples, in (replica, frame) order."""
    with h5py.File(local, "r") as h5f:
        for s in sims:
            g = h5f[s["group"]]
            start = first_frame(s["n_frames"], p["burn_in"])
            pos = g["positions"][:, start:]  # (n_rep, F, n_atoms, 3)
            n_rep, F, n_atoms, _ = pos.shape
            assert (n_rep, n_atoms, F) == (s["n_replicas"], s["n_atoms"], s["n_frames"] - start)
            rung = g["rung_at_frame"][:, start:]
            temps = g["temperatures"][:]
            meta = np.empty((n_rep, F), META)
            meta["simulation_id"] = s["simulation_id"]
            meta["replica"] = np.arange(n_rep)[:, None]
            meta["frame"] = np.arange(start, s["n_frames"])[None, :]
            meta["temperature"] = temps[rung]
            meta["n_atoms"] = n_atoms
            keep = tilt_mask(rung, len(temps), p.get("tilt"), p["seed"], s["simulation_id"])
            yield s, pos[keep], meta[keep]


def simulations(p):
    """``simulations.json``: the release versions and, per simulation, its system, configuration and COM radius."""
    return dict(
        release_versions=p["release_versions"],
        simulations=[
            dict(
                simulation_id=s["simulation_id"],
                sequence=s["group"],
                simulation_cfg=s["simulation_cfg"],
                com_r0_nm=s["com_r0_nm"],
            )
            for s in p["simulations"]
        ],
    )


def check(p, samples):
    """Each sample is its h5 group's ``positions[replica, frame]`` at that frame's temperature."""
    by_h5 = {}  # h5 shard -> samples drawn from it, so each h5 is opened once
    for sample in samples:
        by_h5.setdefault(sample[2]["h5_shard"], []).append(sample)
    for h5_shard, drawn in by_h5.items():
        with open_h5(p["root"], h5_shard, p.get("revision"), p.get("download_dir")) as h:
            for npz_shard, i, s, values, x in drawn:
                g = h[s["group"]]
                rep, fr = values["replica"], values["frame"]
                assert np.array_equal(x, g["positions"][rep, fr]), (npz_shard, i)
                assert values["temperature"] == g["temperatures"][g["rung_at_frame"][rep, fr]], (npz_shard, i)


def name_of(a):
    """The build's directory name: :func:`md_dataloaders.sources.replixdb.dataset_name` of its settings."""
    params = dict(set=a.set, burn_in=a.burn_in, tilt=a.tilt, forcefield=forcefields(a), max_residues=a.max_residues)
    return dataset_name(params)


def add_plan_args(q: argparse.ArgumentParser) -> None:
    q.add_argument("root", help=f"the release: {HUB_ROOT} or a local copy")
    q.add_argument("set", choices=SETS)
    q.add_argument(
        "--burn-in",
        type=float,
        default=0.1,
        help="fraction of every replica's frames dropped from its start (floor(F * n_frames))",
    )
    q.add_argument(
        "--tilt",
        type=float,
        default=8.0,
        metavar="RHO",
        help="temperature tilt: rung k of K keeps RHO^(-k/(K-1)) of its frames, evenly spaced in time "
        "with a random phase (coldest all, hottest 1/RHO; 1: every frame; inf: the coldest rung only); default 8",
    )
    q.add_argument("--forcefield", action="append", help="only this force field (repeatable; default all)")
    q.add_argument(
        "--max-residues",
        type=int,
        metavar="N",
        help="only the systems of at most N amino acids over all their chains (default all)",
    )


PACKING = Packing(
    source="replixdb",
    meta=META,
    fields=FIELDS,
    order=("frame", "replica", "simulation_id"),
    build_params=BUILD_PARAMS,
    file_key="h5_shard",
    add_plan_args=add_plan_args,
    plan=plan,
    read=read,
    simulations=simulations,
    check=check,
    dataset_name=name_of,
)


def main(argv=None):
    packing.main(PACKING, argv, __doc__)


if __name__ == "__main__":
    main()
