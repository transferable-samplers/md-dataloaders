"""Ragged-array shards: ``BBBBB.npz``, each holding exactly ``K`` samples.

Written by a source's build (e.g. :mod:`md_dataloaders.sources.replixdb.build`).

A shard is a columnar ``.npz``: ``positions`` ``(total_atoms, 3)`` float32 (the samples concatenated),
``frame_offsets`` ``(K + 1,)`` (sample ``i`` is ``positions[frame_offsets[i]:frame_offsets[i + 1]]``), its identity
(:data:`IDENTITY`): ``build_id`` (a hash of the build's parameters and inputs), ``build_params`` (JSON of the settings
that define the samples, e.g. ReplixDB's set, burn_in, tilt, seed, forcefield), ``shard_index`` and
``num_shards``, and the per-sample fields: every other key (:func:`shard_fields`), a ``(K, ...)`` array each, whatever
the source wrote (ReplixDB: ``simulation_id``, ``replica``, ``frame``, ``temperature``). A field the same for every
sample of a build (ManyPeptidesMD: ``temperature``) may be stored once instead:
``constant_fields`` (a 1-d str array) names them, and each holds its one value (any shape, e.g. 0-d); the loader
broadcasts it to ``(K, ...)`` (a read-only view, no copy), so from there on a constant is a field like any other.
Fields are decoded with their stored dtypes, and every shard of a build must hold the same ones. So a directory of
shards is self-describing: it can be copied anywhere as bare ``.npz`` files, and the loader needs nothing else (the
build's ``manifest.csv`` and ``plan.json`` are for people). Shards are read whole, so the stream shuffles inside a
shard in memory.

How a build's directory is named, and loading a build by that name, is dataset-specific (:mod:`replixdb`,
:mod:`manypeptides`).

A build keeps per-simulation metadata next to the shards (``simulations.json``,
:mod:`md_dataloaders.sources.simulations`); the format does not read it.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

IDENTITY = ("build_id", "build_params", "shard_index", "num_shards")
CONSTANTS = "constant_fields"  # names the fields stored once for every sample of the shard
RESERVED = ("positions", "frame_offsets", CONSTANTS, *IDENTITY)  # every other key of a shard is a field
UNITS = "nm"  # of positions


def shard_fields(keys: Sequence[str]) -> tuple[str, ...]:
    """The fields among a shard's keys (per-sample and constant): all but :data:`RESERVED`, in the build's order."""
    return tuple(k for k in keys if k not in RESERVED)


def _constant_fields(z: Any, path: str | Path) -> tuple[str, ...]:
    """The names an open shard's ``constant_fields`` lists (none without one), each checked to be a field there."""
    if CONSTANTS not in z.files:
        return ()
    names = tuple(str(n) for n in z[CONSTANTS].reshape(-1))
    if unknown := [n for n in names if n not in shard_fields(z.files)]:
        raise ValueError(f"{path} lists constant fields {unknown} it does not hold")
    return names


def _read_shard(
    path: str | Path, fields: Sequence[str] | None
) -> tuple[dict[str, np.ndarray], tuple[str, ...], tuple[str, ...]]:
    """Shard arrays (``positions``, ``frame_offsets``, ``fields``, :data:`IDENTITY`), fields present, constant ones.

    A constant field is broadcast to ``(K, ...)`` (a read-only view).
    """
    with np.load(path) as z:
        if missing := [k for k in IDENTITY if k not in z.files]:
            raise ValueError(f"{path} has no {missing}: it predates the current shard identity, rebuild it")
        present, constants = shard_fields(z.files), _constant_fields(z, path)
        fields = present if fields is None else tuple(fields)
        if unknown := [f for f in fields if f not in present]:
            raise ValueError(f"{path} has no fields {unknown}: it has {present}")
        arrays = {k: z[k] for k in ("positions", "frame_offsets", *fields, *IDENTITY)}
    k = len(arrays["frame_offsets"]) - 1
    for f in constants:
        if f in arrays:
            arrays[f] = np.broadcast_to(arrays[f], (k, *arrays[f].shape))
    return arrays, present, constants


def load_shard(path: str | Path, fields: Sequence[str] | None = None) -> dict[str, np.ndarray]:
    """Read one shard's ``positions``, ``frame_offsets``, ``fields`` (default: all it has) and :data:`IDENTITY`.

    A constant field (:data:`CONSTANTS`) comes broadcast to ``(K, ...)`` like a per-sample one.

    Raises:
        ValueError: The shard has no identity (built before shards carried one): rebuild it. Or it lacks a requested
            field.
    """
    return _read_shard(path, fields)[0]


def make_sample_decoder(
    fields: Sequence[str], num_dimensions: int = 3
) -> Callable[[dict[str, np.ndarray], int], dict[str, Any]]:
    """Build the ``(shard arrays, i) -> sample dict`` decoder for sample ``i`` of a :func:`load_shard` result.

    Everything is numpy (converting to torch is the caller's job). The sample has ``x``, the
    ``(num_atoms, num_dimensions)`` float32 positions, plus each of ``fields`` (which the shard arrays must hold,
    e.g. :attr:`RaggedArrayShards.fields`) as its ``i``-th entry with the stored dtype: a 0-d array for a ``(K,)``
    field. For ReplixDB, ``simulation_id`` (int32, the release's index.csv id), ``replica`` (int16) and ``frame``
    (int32; the sample is the h5 group's ``positions[replica, frame]``) and ``temperature`` (float32, K).
    """
    fields = tuple(fields)

    def make_sample(shard: dict[str, np.ndarray], i: int) -> dict[str, Any]:
        o = shard["frame_offsets"]
        out: dict[str, Any] = {"x": shard["positions"][o[i] : o[i + 1]].reshape(-1, num_dimensions).copy()}
        for f in fields:
            out[f] = np.array(shard[f][i])
        return out

    return make_sample


@dataclass(frozen=True)
class RaggedArrayShards:
    """A directory's shards in index order (``paths[i]`` is ``{i:05d}.npz``).

    All are from build ``build_id`` (made with ``build_params``, e.g.
    ``{"set": "small", "burn_in": 0.1, "tilt": 8.0, ...}``), each holding ``samples_per_shard`` and the
    per-sample ``fields`` (read from shard 0; ``constant_fields`` are those among them stored once per shard).
    """

    paths: tuple[str, ...]
    samples_per_shard: int
    build_id: str
    build_params: dict[str, Any]
    fields: tuple[str, ...] = ()
    units: str = UNITS
    constant_fields: tuple[str, ...] = ()

    def check_fields(self, fields: Sequence[str] | None) -> tuple[str, ...]:
        """``fields`` as a tuple, :attr:`fields` (all of them) if ``None``.

        Raises:
            ValueError: One is not a field of these shards.
        """
        if fields is None:
            return self.fields
        if unknown := [f for f in fields if f not in self.fields]:
            raise ValueError(f"fields {unknown} do not exist in build {self.build_id}: it has {self.fields}")
        return tuple(fields)

    def load(self, index: int, fields: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """:func:`load_shard` of ``paths[index]`` (``fields`` default all), checked to belong here.

        Checked with :meth:`verify`, and that it holds the same fields as shard 0.

        Raises:
            RuntimeError: It does not.
        """
        arrays, present, constants = _read_shard(self.paths[index], self.check_fields(fields))
        if (present, constants) != (self.fields, self.constant_fields):
            raise RuntimeError(
                f"[ragged_array] {self.paths[index]} holds fields {present} (constant {constants}), shard 0 "
                f"{self.fields} (constant {self.constant_fields}): shards from different builds are mixed in this "
                "directory"
            )
        self.verify(index, arrays)
        return arrays

    def verify(self, index: int, arrays: dict[str, np.ndarray]) -> None:
        """Check that a :func:`load_shard` result of ``paths[index]`` belongs here: same build, that index, ``K``.

        Raises:
            RuntimeError: It does not (a shard from another build, renamed, or of another size). Every position the
                stream derives from the step assumes it does, so it fails instead of silently streaming it.
        """
        got = (
            str(arrays["build_id"]),
            int(arrays["shard_index"]),
            int(arrays["num_shards"]),
            len(arrays["frame_offsets"]) - 1,
            json.loads(str(arrays["build_params"])),
        )
        want = (self.build_id, index, len(self.paths), self.samples_per_shard, self.build_params)
        if got != want:
            raise RuntimeError(
                f"[ragged_array] {self.paths[index]} is shard {got[1]} of {got[2]} with {got[3]} samples "
                f"from build {got[0]}, "
                f"expected shard {want[1]} of {want[2]} with {want[3]} from build {want[0]} (params {got[4]}, expected "
                f"{want[4]}): shards from different "
                "builds (or renamed) are mixed in this directory"
            )


def _is_shard_name(name: str) -> bool:
    """Whether ``name`` is ``NNNNN.npz`` (five ASCII digits)."""
    stem, ext = name[:5], name[5:]
    return ext == ".npz" and stem.isascii() and stem.isdigit()


def load_ragged_array_shards(out_dir: str | Path, expect: dict[str, Any] | None = None) -> RaggedArrayShards:
    """List a directory's shards and read shard 0's identity; every other shard is verified when the stream loads it.

    ``expect``: build parameters the data must have been made with, e.g. ``{"set": "small", "burn_in": 0.1,
    "tilt": 4}`` (compared with ``==``, so 4 matches 4.0); the directory name is not trusted for this. Expecting
    ``None`` accepts a build without that parameter: a filter added to the build script later was not applied to an
    older build.

    Only the ``.npz`` files are needed. A missing shard or a stray ``NNNNN.npz`` from a bigger build is caught here
    (the count must match ``num_shards``); a shard from another build with the same count, or a renamed one, when it
    is loaded (:meth:`RaggedArrayShards.verify`).

    Raises:
        FileNotFoundError: No shards, or some are missing. The stream indexes shards by position, so nothing is
            skipped silently.
        ValueError: There are more shards than the build made, or ``expect`` names a parameter the build does not
            have or a different value.
    """
    out_dir = Path(out_dir)
    present = {p.name for p in out_dir.glob("*.npz") if _is_shard_name(p.name)}
    if "00000.npz" not in present:
        raise FileNotFoundError(f"{out_dir}/00000.npz not found ({len(present)} NNNNN.npz shards there)")
    with np.load(out_dir / "00000.npz") as z:
        if missing := [k for k in IDENTITY if k not in z.files]:
            raise ValueError(
                f"{out_dir}/00000.npz has no {missing}: it predates the current shard identity, rebuild it"
            )
        build_id, n, k = str(z["build_id"]), int(z["num_shards"]), len(z["frame_offsets"]) - 1
        params, fields = json.loads(str(z["build_params"])), shard_fields(z.files)
        constants = _constant_fields(z, out_dir / "00000.npz")
    absent = "<absent>"
    if expect and (
        wrong := {
            key: params.get(key, absent)
            for key, v in expect.items()
            if params.get(key, None if v is None else absent) != v
        }
    ):
        raise ValueError(
            f"{out_dir} was built with {wrong}, expected { ({key: expect[key] for key in wrong}) } "
            f"(build {build_id}: {params})"
        )
    names = [f"{i:05d}.npz" for i in range(n)]
    if missing := [m for m in names if m not in present]:
        raise FileNotFoundError(
            f"{len(missing)} of {n} shards of build {build_id} missing from {out_dir} (e.g. {missing[:5]})"
        )
    if extra := sorted(present - set(names)):
        raise ValueError(
            f"{out_dir} holds {len(extra)} shards beyond build {build_id}'s {n} (e.g. {extra[:5]}): "
            "another build's files are mixed in"
        )
    if k <= 0:
        raise ValueError(f"{out_dir}/00000.npz holds no samples")
    return RaggedArrayShards(
        tuple(str(out_dir / m) for m in names), k, build_id, params, fields, constant_fields=constants
    )


def ragged_array_fingerprints(shards: RaggedArrayShards) -> dict[str, str]:
    """Identifying info to record with the step and compare on resume.

    That is the build (which fixes everything about the data) and the shard count and size the stream's arithmetic
    depends on. Independent of where the files are.
    """
    return {
        "ragged_array_build": shards.build_id,
        "ragged_array_num_shards": str(len(shards.paths)),
        "ragged_array_samples_per_shard": str(shards.samples_per_shard),
    }
