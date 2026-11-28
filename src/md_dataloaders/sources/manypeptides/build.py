"""Pack the training trajectories of ManyPeptidesMD into a build of shuffled, equal-size npz shards.

The steps, the shard layout and the determinism are :mod:`md_dataloaders.sources.packing`'s; this is what is
ManyPeptidesMD's own. Run it as a module::

    python -m md_dataloaders.sources.manypeptides.build run ROOT DST [--workers W] ...

``ROOT`` is the release: ``hf://datasets/transferable-samplers/many-peptides-md`` (:data:`HUB_ROOT`) or a local copy
holding ``trajectories/train/``: one npz per peptide with its ``sequence`` and ``positions`` ``(frames, atoms, 3)``
float32 nm, one 310 K trajectory each. Every frame is a sample (no burn-in: the release's trajectories already start
equilibrated). Only the training set is packed: val and test are small enough to load directly
(:mod:`.evaluation`).

Per sample a shard holds ``simulation_id`` (int32: the trajectory's index among ``trajectories/train``'s npz files in
path order; ``simulations.json`` maps it to the sequence, written ``H-<sequence>-OH`` since every peptide is a
zwitterion) and ``frame`` (int32): the sample is the trajectory's ``positions[frame]`` exactly. ``temperature`` (310,
float32) is the same for every sample, so it is stored once as a constant field.
"""

import argparse
import sys
import time
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from md_dataloaders.simulation_cfgs import simulation_cfg_idx
from md_dataloaders.sources import packing
from md_dataloaders.sources.manypeptides import DATASET_NAME
from md_dataloaders.sources.manypeptides.pdbs import C_TERMINUS, N_TERMINUS
from md_dataloaders.sources.packing import Packing

HUB_ROOT = "hf://datasets/transferable-samplers/many-peptides-md"
META = np.dtype([("simulation_id", "<i4"), ("frame", "<i4"), ("n_atoms", "<i4")])
FIELDS = ("simulation_id", "frame")
TRAJECTORIES = "trajectories/train/"
TEMPERATURE_K = 310.0  # every ManyPeptidesMD trajectory (OpenMM LangevinMiddleIntegrator at 310 K)
SIMULATION_CFG = "manypeptides"  # md_dataloaders.simulation_cfgs: amber14-all + implicit/obc1 (OpenMM)
CONSTANTS = ("temperature",)
BUILD_PARAMS = ("seed",)


def open_npz(root, path, revision=None, download_dir=None, block_size=1 << 20):
    """A source npz as a binary file: local, downloaded to the download dir, or (range reads) on the Hub."""
    local = packing.local_file(root, path, revision, download_dir)
    return open(local, "rb") if local is not None else packing.open_remote(root, path, revision, block_size)


def npy_header(m):
    """(shape, dtype, header bytes) of an npy stream positioned at its start (the stream is left after the header)."""
    version = np.lib.format.read_magic(m)
    read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    shape, fortran, dtype = read(m)
    if fortran:
        raise ValueError("Fortran-ordered positions")
    return shape, str(dtype), m.tell()


def read_header(root, revision, path, download_dir=None):
    """(sequence, positions shape, positions dtype) of a source npz, reading only its zip directory, sequence.npy and
    the start of positions.npy."""
    with open_npz(root, path, revision, download_dir, block_size=1 << 16) as f, zipfile.ZipFile(f) as z:
        with z.open("sequence.npy") as m:
            sequence = str(np.lib.format.read_array(m))
        with z.open("positions.npy") as m:
            shape, dtype, _ = npy_header(m)
    return sequence, tuple(shape), dtype


def read_frame(root, revision, path, frame, download_dir=None):
    """positions[frame] of a source npz, seeking to it (a range read for a stored member; a compressed one is
    decompressed up to it)."""
    with open_npz(root, path, revision, download_dir) as f, zipfile.ZipFile(f) as z, z.open("positions.npy") as m:
        (_, n_atoms, d), dtype, start = npy_header(m)
        row = n_atoms * d * np.dtype(dtype).itemsize
        m.seek(start + frame * row)
        return np.frombuffer(m.read(row), dtype).reshape(n_atoms, d)


def zwitterion(sequence):
    """``sequence`` (one-letter codes) as written in plan.json and simulations.json: ``H-<sequence>-OH``, every
    ManyPeptidesMD peptide having free (zwitterionic) N- and C-termini."""
    return f"{N_TERMINUS}{sequence}{C_TERMINUS}"


def list_trajectories(a):
    """(root, revision, every npz path under trajectories/train in path order)."""
    if packing.is_hub(a.root):
        root = a.root.rstrip("/")
        revision, files = packing.hub_files(root, a.revision, TRAJECTORIES[:-1])
        paths = [path for path in files if path.endswith(".npz")]
    else:
        root, revision = Path(a.root).resolve(), None
        paths = [str(f.relative_to(root)) for f in (root / TRAJECTORIES).rglob("*.npz")]
    if not paths:
        sys.exit(f"no npz files under {a.root}/{TRAJECTORIES}")
    return root, revision, sorted(paths)


def plan(a):
    """ManyPeptidesMD's part of the plan: every training trajectory, every frame of it a sample."""
    simulation_cfg_idx(SIMULATION_CFG)  # registered in md_dataloaders.simulation_cfgs, or fail now
    root, revision, paths = list_trajectories(a)
    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as ex:
        heads = list(ex.map(lambda path: read_header(str(root), revision, path, a.keep_downloads), paths))
    print(f"plan: headers of {len(paths)} npz files in {time.time() - t0:.0f} s")
    sims = []
    for simulation_id, (path, (sequence, shape, dtype)) in enumerate(zip(paths, heads, strict=True)):
        if sequence != Path(path).stem:
            sys.exit(f"{path}: holds sequence {sequence!r}, not its file name's")
        if dtype != "float32":  # scatter writes the raw bytes, pack reads them as float32
            sys.exit(f"{path}: positions are {dtype}, not float32")
        if len(shape) != 3 or shape[2] != 3 or 0 in shape:
            sys.exit(f"{path}: positions {shape} are not (frames, atoms, 3) with frames and atoms")
        n_frames, n_atoms, _ = shape
        sims.append(
            dict(
                simulation_id=simulation_id,
                path=path,
                sequence=zwitterion(sequence),
                n_frames=n_frames,
                n_atoms=n_atoms,
                samples=n_frames,  # every frame is a sample
                atoms=n_frames * n_atoms,
            )
        )
    if len({s["sequence"] for s in sims}) != len(sims):
        sys.exit("a sequence appears twice in the training set")
    return dict(
        root=str(root),
        revision=revision,
        temperature=TEMPERATURE_K,
        simulation_cfg=SIMULATION_CFG,
        simulations=sims,
    )


def read(p, local, sims) -> Iterator[tuple[dict, np.ndarray, np.ndarray]]:
    """A source npz's one simulation with every frame, in frame order."""
    (s,) = sims
    with np.load(local) as z:
        assert zwitterion(str(z["sequence"])) == s["sequence"], (s["path"], str(z["sequence"]))
        pos = z["positions"]
    assert pos.shape == (s["n_frames"], s["n_atoms"], 3), (s["path"], pos.shape)
    meta = np.empty(s["n_frames"], META)
    meta["simulation_id"] = s["simulation_id"]
    meta["frame"] = np.arange(s["n_frames"])
    meta["n_atoms"] = s["n_atoms"]
    yield s, pos, meta


def constants(p):
    """The fields stored once per shard: the temperature, and the list naming it."""
    return dict(temperature=np.float32(p["temperature"]), constant_fields=np.array(CONSTANTS))


def simulations(p):
    """``simulations.json``: the release's revision and, per simulation, its sequence and configuration."""
    return dict(
        revision=p["revision"],
        simulations=[
            dict(
                simulation_id=s["simulation_id"],
                sequence=s["sequence"],
                simulation_cfg=p["simulation_cfg"],
                com_r0_nm=None,
            )
            for s in p["simulations"]
        ],
    )


def check(p, samples):
    """Each sample is its trajectory's ``positions[frame]``."""
    samples = sorted(samples, key=lambda sample: sample[2]["path"])  # an npz's samples together
    for npz_shard, i, s, values, x in samples:
        frame = int(values["frame"])
        want = read_frame(p["root"], p.get("revision"), s["path"], frame, p.get("download_dir"))
        assert np.array_equal(x, want), (npz_shard, i, s["path"], frame)


def name_of(a):
    """The build's directory name: there is one build."""
    return DATASET_NAME


def add_plan_args(q: argparse.ArgumentParser) -> None:
    q.add_argument("root", help=f"the release: {HUB_ROOT} or a local copy holding {TRAJECTORIES}")


PACKING = Packing(
    source="manypeptides",
    meta=META,
    fields=FIELDS,
    order=("frame", "simulation_id"),
    build_params=BUILD_PARAMS,
    file_key="path",
    add_plan_args=add_plan_args,
    plan=plan,
    read=read,
    simulations=simulations,
    check=check,
    dataset_name=name_of,
    constants=constants,
)


def main(argv=None):
    packing.main(PACKING, argv, __doc__)


if __name__ == "__main__":
    main()
