"""Synthesise small ragged-array shards and step-stream callables for tests.

Samples are self-identifying (``simulation_id`` is the shard, ``frame`` the index within it), so a test can
assert the exact sequence a stream produced rather than just its length.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from md_dataloaders.simulation_cfgs import SIMULATION_CFGS

SEQUENCES = ["AK", "EIIYG", "MRNCQHD", "PYRDFRT", "GIRTKCGS", "WPVIPCPW"]


def write_ragged_array_dir(
    dirpath: Path,
    num_shards: int,
    samples_per_shard: int,
    seed: int = 0,
    build_id: str | None = None,
    build_params: dict | None = None,
    sequences: list[str] | None = None,
    atom_counts: dict[str, int] | None = None,
    com_r0_dimers_only: bool = False,
    cfgs: Sequence[str] = SIMULATION_CFGS,
) -> None:
    """Write equal-size, self-describing ragged-array shards in the ReplixDB build's format.

    The format is :mod:`.sources.replixdb.build`'s.

    Samples are self-identifying: ``simulation_id`` is the shard, ``frame`` the sample's index within it, ``replica``
    0 and ``temperature`` ``300 + frame``; atom counts vary per sample (drawn from ``seed``) and ``x`` is filled with
    ``frame``. ``build_id`` defaults to one derived from the arguments, ``build_params`` to a small/burn 0.1/tilt 1
    build's. ``simulations.json`` gives simulation ``b`` the sequence ``sequences[b % len(sequences)]``
    (``sequences`` defaults to :data:`SEQUENCES`), the
    simulation configuration ``cfg_of(b, cfgs)`` and the COM restraint radius ``com_r0_of(b)``.

    ``atom_counts`` (sequence -> atoms) makes the frames those of real systems: every sample of shard ``b`` has its
    sequence's atom count and standard-normal positions (drawn from ``seed``). ``com_r0_dimers_only``: a monomer's
    simulation gets no COM radius (a real build's: only a two-chain sequence, named with ``_``, has one).
    """
    rng = np.random.default_rng(seed)
    sequences = SEQUENCES if sequences is None else sequences
    build_id = build_id or f"test-{num_shards}-{samples_per_shard}-{seed}"
    params = json.dumps(
        build_params or {"set": "small", "burn_in": 0.1, "tilt": 1.0, "seed": seed, "forcefield": None},
        sort_keys=True,
    )
    dirpath.mkdir(parents=True, exist_ok=True)
    for b in range(num_shards):
        frames = np.arange(samples_per_shard, dtype=np.int32)
        if atom_counts is None:
            atoms = rng.integers(2, 6, size=samples_per_shard)
            positions = np.repeat(frames.astype(np.float32), atoms)[:, None].repeat(3, axis=1)
        else:
            atoms = np.full(samples_per_shard, atom_counts[sequences[b % len(sequences)]])
            positions = rng.standard_normal((int(atoms.sum()), 3)).astype(np.float32)
        np.savez(
            dirpath / f"{b:05d}.npz",
            positions=positions,
            frame_offsets=np.concatenate([[0], np.cumsum(atoms)]).astype(np.int64),
            simulation_id=np.full(samples_per_shard, b, np.int32),
            replica=np.zeros(samples_per_shard, np.int16),
            frame=frames,
            temperature=(300 + frames).astype(np.float32),
            build_id=np.array(build_id),
            build_params=np.array(params),
            shard_index=np.int64(b),
            num_shards=np.int64(num_shards),
        )
    sims = [
        {
            "simulation_id": b,
            "sequence": sequences[b % len(sequences)],
            "simulation_cfg": cfg_of(b, cfgs),
            "com_r0_nm": None if com_r0_dimers_only and "_" not in sequences[b % len(sequences)] else com_r0_of(b),
        }
        for b in range(num_shards)
    ]
    (dirpath / "simulations.json").write_text(
        json.dumps({"build_id": build_id, "release_versions": RELEASE_VERSIONS, "simulations": sims})
    )


RELEASE_VERSIONS = {"format_version": 5, "simulation_version": 1, "stats_version": 1}


def cfg_of(simulation_id: int, cfgs: Sequence[str] = SIMULATION_CFGS) -> str:
    """The simulation configuration :func:`write_ragged_array_dir` gives a simulation: they cycle through ``cfgs``."""
    return cfgs[simulation_id % len(cfgs)]


def com_r0_of(simulation_id: int) -> float | None:
    """The COM restraint radius :func:`write_ragged_array_dir` gives a simulation: odd ids are dimers."""
    return 2.5 + simulation_id / 8 if simulation_id % 2 else None


def toy_transform(sample: dict, rng: np.random.Generator) -> dict:
    """A step-stream ``transform`` for tests: the sample's identity plus a draw from its generator."""
    return {
        "id": np.array([int(sample["simulation_id"]), int(sample["frame"])], np.int64),
        "seq_idx": sample["seq_idx"],
        "noise": np.float64(rng.standard_normal()),
        "x0": sample["x"][0],
        "sequence": sample["sequence"],
        "com_r0_nm": sample["attributes"]["com_r0_nm"],
        "simulation_cfg_idx": sample["attributes"]["simulation_cfg_idx"],
        "num_chains": sample["attributes"]["num_chains"],
    }


def toy_batch(samples: list[dict]) -> dict:
    """A step-stream ``batch`` for tests: stack every array leaf (drops ``sequence``), nested to exercise the merge."""
    return {
        "id": np.stack([s["id"] for s in samples]),
        "aux": {
            "noise": np.stack([s["noise"] for s in samples]),
            "x0": np.stack([s["x0"] for s in samples]),
            "seq_idx": np.stack([s["seq_idx"] for s in samples]),
            "com_r0_nm": np.stack([s["com_r0_nm"] for s in samples]),
            "simulation_cfg_idx": np.stack([s["simulation_cfg_idx"] for s in samples]),
            "num_chains": np.stack([s["num_chains"] for s in samples]),
        },
    }


def ragged_batch(samples: list[dict]) -> dict:
    """A step-stream ``batch`` that breaks the contract: its trailing shape depends on the first sample's frame."""
    return {
        "id": np.stack([s["id"] for s in samples]),
        "bad": np.zeros((len(samples), 1 + int(samples[0]["id"][1]) % 2)),
    }


def mixed_toy_transform(sample: dict, rng: np.random.Generator) -> dict:
    """:func:`toy_transform` keeping the mix's ``source_idx``."""
    return {**toy_transform(sample, rng), "source_idx": sample["source_idx"]}


def mixed_toy_batch(samples: list[dict]) -> dict:
    """:func:`toy_batch` plus ``source_idx``."""
    return {**toy_batch(samples), "source_idx": np.stack([s["source_idx"] for s in samples])}
