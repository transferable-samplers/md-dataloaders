"""The preprocessing cache's files: one npz per type in a directory, each with its own header.

A type is added, or one rebuilt, without rewriting the others::

    chains      (C,) str        the build's chains, sorted: the rows
    build_id    () str
    version     () int64        the type's version
    stamp       () str          hash of the tables the type is computed from (vocabulary, definitions, force field)
    <arrays>

A file whose header differs from what is asked for (another version, stamp, build or chain list) is stale.
"""

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from md_dataloaders.topology.read import Topology

CACHE_DIR = "preprocessing_cache"  # under a build's directory


def no_stamp() -> str:
    """The stamp of a type read straight off the topology."""
    return ""


@dataclass(frozen=True)
class CacheType:
    """One file of the cache, declared by the module that computes it.

    ``name``: the file is ``<name>.npz``. ``version``: bumped when the arrays change form. ``stamp``: hash of the
    tables the arrays are computed from, called when a header is written or compared. ``compute``: the arrays for a
    list of one-chain topologies, one row per chain (None: a type that is not computed from a topology, whose module
    writes it with :func:`write_arrays`).
    """

    name: str
    version: int
    stamp: Callable[[], str] = no_stamp
    compute: Callable[[Sequence[Topology]], dict[str, np.ndarray]] | None = None


def ragged_int16(values: Sequence[np.ndarray]) -> np.ndarray:
    """The chains' rows concatenated, int16."""
    return np.concatenate(values).astype(np.int16) if len(values) else np.empty(0, np.int16)


def _header(type_: CacheType, build_id: str, chains: Sequence[str]) -> dict[str, np.ndarray]:
    return {
        "chains": np.array(list(chains), dtype=np.str_),
        "build_id": np.array(build_id),
        "version": np.int64(type_.version),
        "stamp": np.array(type_.stamp()),
    }


def write_arrays(
    cache_dir: Path, type_: CacheType, build_id: str, chains: Sequence[str], arrays: Mapping[str, np.ndarray]
) -> None:
    """Write ``arrays`` (one row per chain of ``chains``) as ``<cache_dir>/<type_.name>.npz``, with its header.

    To a temporary file, then renamed over it.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f".{type_.name}.{os.getpid()}.tmp.npz"
    np.savez(tmp, **_header(type_, build_id, chains), **arrays)
    tmp.replace(cache_dir / f"{type_.name}.npz")


def read_type(cache_dir: Path, type_: CacheType, build_id: str, chains: Sequence[str]) -> dict[str, np.ndarray] | None:
    """The arrays of ``<cache_dir>/<type_.name>.npz``, or None if it is missing or stale."""
    path = cache_dir / f"{type_.name}.npz"
    if not path.is_file():
        return None
    with np.load(path) as file:
        arrays = {key: file[key] for key in file.files}
    header = _header(type_, build_id, chains)
    if any(key not in arrays or not np.array_equal(arrays[key], value) for key, value in header.items()):
        return None
    return {key: value for key, value in arrays.items() if key not in header}
