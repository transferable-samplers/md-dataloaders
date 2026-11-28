"""A build's topology: its chains, and their cached encodings and permutations as unpadded ragged arrays.

Everything is stored per chain, not per system: a system is its chains concatenated at run time, in whatever order
they are presented (:mod:`md_dataloaders.transforms.static`), so a dimer costs nothing beyond its two chains and the
order of its chains is not baked in. Filling the cache checks that a chain has the same atoms and residues in every
system (and under every simulation configuration) that holds it.

One file per type (:mod:`.store`) in a directory (``<build>/preprocessing_cache`` by default); a ragged array is
delimited by ``layout``'s sizes. The types computed from a topology are :data:`TOPOLOGY_TYPES`: the two read straight
off it (here: ``layout``, ``num_atoms`` and ``num_residues`` ``(C,)`` int32; ``atom_residue``, each atom's residue
within the chain, 0-based, ``values`` int16 ragged over atoms) and those the encoding and permutation modules declare
(their ``CACHE_TYPES``). A new module's types are added to :data:`TOPOLOGY_TYPES`, nothing else here changes.

:func:`load_build_topology` reads the types asked for into a :class:`BuildTopology`, first rebuilding from the PDBs
those that are missing or stale (another version, stamp, build or chain list); a type not asked for is neither read
nor rebuilt. The CLI fills a build's cache ahead of training::

    python -m md_dataloaders.cache --source replixdb --build <root>/<name> --pdb-root <replixdb root>
"""

import hashlib
import multiprocessing
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from md_dataloaders.cache.store import CACHE_DIR, CacheType, ragged_int16, read_type, write_arrays
from md_dataloaders.encodings.names import CACHE_TYPES as NAME_TYPES
from md_dataloaders.permutations.by_residue import CACHE_TYPES as BY_RESIDUE_TYPES
from md_dataloaders.permutations.by_residue import MAX_CHAINS
from md_dataloaders.topology.read import Topology, read_topology, split_chains

LAYOUT = "layout"  # always loaded: the chains' sizes


def _layout(chains: Sequence[Topology]) -> dict[str, np.ndarray]:
    return {
        "num_atoms": np.array([t.num_atoms for t in chains], np.int32),
        "num_residues": np.array([t.num_residues for t in chains], np.int32),
    }


def _atom_residue(chains: Sequence[Topology]) -> dict[str, np.ndarray]:
    return {"values": ragged_int16([t.atom_residue for t in chains])}


# Every type computed from a topology, by name: a new encoding or permutation module's CACHE_TYPES go here.
TOPOLOGY_TYPES: dict[str, CacheType] = {
    type_.name: type_
    for type_ in (
        CacheType(LAYOUT, 2, compute=_layout),
        CacheType("atom_residue", 2, compute=_atom_residue),
        *NAME_TYPES,
        *BY_RESIDUE_TYPES,
    )
}
TYPES = tuple(TOPOLOGY_TYPES)


def compute_type(type_: str, chains: Sequence[Topology]) -> dict[str, np.ndarray]:
    """The arrays of ``type_`` for the one-chain topologies ``chains``."""
    if type_ not in TOPOLOGY_TYPES:
        raise ValueError(f"unknown preprocessing type {type_!r}; there are {TYPES}")
    return TOPOLOGY_TYPES[type_].compute(chains)


@dataclass(frozen=True, eq=False)
class BuildTopology:
    """The chains of a build's systems, and the cache types loaded for them.

    ``system_chains`` ``(S, MAX_CHAINS)`` int32: row ``seq_idx`` holds the rows (into ``chains``) of that system's
    chains, in the build's order, ``-1`` past its last. ``atom_offsets`` / ``residue_offsets`` ``(C + 1,)`` delimit a
    chain in the ragged arrays. ``arrays[type]`` holds a loaded type's arrays (:data:`TOPOLOGY_TYPES`);
    :meth:`require` raises for one that was not loaded.
    """

    build_id: str
    sequences: tuple[str, ...]
    chains: tuple[str, ...]
    system_chains: np.ndarray = field(repr=False)
    atom_offsets: np.ndarray = field(repr=False)
    residue_offsets: np.ndarray = field(repr=False)
    arrays: dict[str, dict[str, np.ndarray]] = field(repr=False)

    def require(self, *types: str) -> None:
        """Check that ``types`` were loaded.

        Raises:
            ValueError: Naming the missing ones.
        """
        missing = [t for t in types if t not in self.arrays]
        if missing:
            raise ValueError(f"preprocessing types {missing} were not loaded (loaded: {sorted(self.arrays)})")

    def chain_rows(self, seq_idx: int) -> list[int]:
        """The rows of system ``seq_idx``'s chains, in the build's order."""
        return [c for c in self.system_chains[seq_idx].tolist() if c >= 0]

    def _system_totals(self, per_chain: np.ndarray) -> np.ndarray:
        padded = np.append(per_chain, 0)  # row -1 (no chain) counts nothing
        return padded[self.system_chains].sum(axis=1)

    @property
    def system_atoms(self) -> np.ndarray:
        """``(S,)`` atom count of every system."""
        return self._system_totals(np.diff(self.atom_offsets))

    @property
    def system_residues(self) -> np.ndarray:
        """``(S,)`` residue count of every system."""
        return self._system_totals(np.diff(self.residue_offsets))

    def check_fits(self, max_atoms: int, max_residues: int) -> None:
        """Every system fits the padded sizes.

        Raises:
            ValueError: Listing the systems that do not (:class:`md_dataloaders.transforms.Pad` would fail on them
                mid-training).
        """
        atoms, residues = self.system_atoms, self.system_residues
        too_big = [
            (self.sequences[i], int(atoms[i]), int(residues[i]))
            for i in np.flatnonzero((atoms > max_atoms) | (residues > max_residues)).tolist()
        ]
        if too_big:
            raise ValueError(
                f"{len(too_big)} systems exceed max_atoms={max_atoms} / max_residues={max_residues} "
                f"(sequence, atoms, residues): {too_big[:5]}"
            )

    def fingerprint(self) -> str:
        """Hash of the systems, their chains and the loaded arrays: a change means other samples."""
        digest = hashlib.sha1(usedforsecurity=False)
        digest.update("\n".join((*self.sequences, "", *self.chains)).encode())
        digest.update(np.ascontiguousarray(self.system_chains).tobytes())
        for type_ in sorted(self.arrays):
            for key in sorted(self.arrays[type_]):
                digest.update(f"{type_}/{key}".encode())
                digest.update(np.ascontiguousarray(self.arrays[type_][key]).tobytes())
        return digest.hexdigest()[:16]


def _assemble(
    build_id: str,
    sequences: Sequence[str],
    chain_names: Sequence[Sequence[str]],
    chains: Sequence[str],
    arrays: dict[str, dict[str, np.ndarray]],
) -> BuildTopology:
    row = {name: i for i, name in enumerate(chains)}
    system_chains = np.full((len(sequences), MAX_CHAINS), -1, np.int32)
    for i, names in enumerate(chain_names):
        system_chains[i, : len(names)] = [row[name] for name in names]
    layout = arrays[LAYOUT]
    offsets = [np.concatenate([[0], np.cumsum(layout[k], dtype=np.int64)]) for k in ("num_atoms", "num_residues")]
    return BuildTopology(build_id, tuple(sequences), tuple(chains), system_chains, *offsets, arrays)


def _check_chain_names(sequences: Sequence[str], chain_names: Sequence[Sequence[str]]) -> tuple[str, ...]:
    """The sorted chains of the systems.

    Raises:
        ValueError: A system has no chain, or more than :data:`md_dataloaders.permutations.by_residue.MAX_CHAINS`.
    """
    if len(chain_names) != len(sequences):
        raise ValueError(f"{len(chain_names)} chain lists for {len(sequences)} sequences")
    for sequence, names in zip(sequences, chain_names, strict=True):
        if not 1 <= len(names) <= MAX_CHAINS:
            raise ValueError(f"{sequence} has {len(names)} chains: 1 to {MAX_CHAINS} are supported")
    return tuple(sorted({name for names in chain_names for name in names}))


def _with_layout(types: Sequence[str]) -> tuple[str, ...]:
    unknown = [t for t in types if t not in TYPES]
    if unknown:
        raise ValueError(f"unknown preprocessing types {unknown}; there are {TYPES}")
    return tuple(t for t in TYPES if t == LAYOUT or t in types)


def build_topology(
    sequences: Sequence[str],
    topologies: Sequence[Topology],
    types: Sequence[str] = TYPES,
    build_id: str = "",
) -> BuildTopology:
    """The :class:`BuildTopology` of systems with ``topologies``, computed in memory: no cache is read or written.

    Each system's chains are rows of their own, named ``<sequence>/<chain index>`` (nothing is shared between
    systems). For a held-out system, or tests.
    """
    chain_names = [[f"{s}/{c}" for c in range(t.num_chains)] for s, t in zip(sequences, topologies, strict=True)]
    by_name = {
        name: chain
        for names, t in zip(chain_names, topologies, strict=True)
        for name, chain in zip(names, split_chains(t), strict=True)
    }
    chains = _check_chain_names(sequences, chain_names)
    arrays = {type_: compute_type(type_, [by_name[c] for c in chains]) for type_ in _with_layout(types)}
    return _assemble(build_id, sequences, chain_names, chains, arrays)


def load_build_topology(
    cache_dir: str | Path,
    build_id: str,
    sequences: Sequence[str],
    chain_names: Sequence[Sequence[str]],
    chain_topologies: Callable[[], Mapping[str, Topology]],
    types: Sequence[str] = TYPES,
) -> BuildTopology:
    """The :class:`BuildTopology` of build ``build_id`` with ``types`` loaded from ``cache_dir``.

    ``chain_names[i]``: the names of system ``sequences[i]``'s chains. ``chain_topologies()`` returns every chain's
    one-chain topology by name; it is called (once) only if a requested file is missing or stale, and only those
    files are written. ``layout`` is always loaded.
    """
    cache_dir = Path(cache_dir)
    chains = _check_chain_names(sequences, chain_names)
    arrays = {t: read_type(cache_dir, TOPOLOGY_TYPES[t], build_id, chains) for t in _with_layout(types)}
    stale = [type_ for type_, loaded in arrays.items() if loaded is None]
    if stale:
        by_name = chain_topologies()
        topologies = [by_name[c] for c in chains]
        for type_ in stale:
            cache_type = TOPOLOGY_TYPES[type_]
            write_arrays(cache_dir, cache_type, build_id, chains, cache_type.compute(topologies))
            arrays[type_] = read_type(cache_dir, cache_type, build_id, chains)
    return _assemble(build_id, sequences, chain_names, chains, arrays)


def spawn_pool(workers: int) -> ProcessPoolExecutor:
    """A pool of ``workers`` spawned processes, for filling a preprocessing cache.

    Spawned, not forked: the cache is usually filled from a training process, and a parent with JAX (or any other
    threads) running does not survive a fork.
    """
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))


def read_system_chains(sequence: str, chain_names: Sequence[str], paths: Sequence[Path]) -> list[Topology]:
    """The one-chain topologies of system ``sequence``'s chains, from its PDBs (one per simulation configuration).

    Raises:
        FileNotFoundError: ``paths`` is empty.
        ValueError: A PDB does not hold ``len(chain_names)`` chains, or two PDBs disagree on the system's atoms,
            residues or chains.
    """
    if not paths:
        raise FileNotFoundError(f"{sequence}: no PDB")
    first = read_topology(paths[0])
    if first.num_chains != len(chain_names):
        raise ValueError(f"{sequence}: {paths[0]} has {first.num_chains} chains, its name {len(chain_names)}")
    for path in paths[1:]:
        if not first.same_names(read_topology(path)):
            raise ValueError(f"{sequence}: {paths[0]} and {path} name different atoms, residues or chains")
    return split_chains(first)


def read_chain_topologies(
    sequences: Sequence[str],
    chain_names: Sequence[Sequence[str]],
    paths: Sequence[Sequence[Path]],
    workers: int = 0,
) -> dict[str, Topology]:
    """Every chain's one-chain topology by name, read from the systems' PDBs (``paths[i]``: ``sequences[i]``'s).

    ``workers``: processes to read with (0: in this one).

    Raises:
        ValueError: A chain has different atoms or residues in two systems (or see :func:`read_system_chains`).
    """
    if workers <= 0:
        per_system = [read_system_chains(*args) for args in zip(sequences, chain_names, paths, strict=True)]
    else:
        with spawn_pool(workers) as pool:
            per_system = list(pool.map(read_system_chains, sequences, chain_names, paths, chunksize=256))
    by_name: dict[str, Topology] = {}
    first_in: dict[str, str] = {}
    for sequence, names, chains in zip(sequences, chain_names, per_system, strict=True):
        for name, chain in zip(names, chains, strict=True):
            if name not in by_name:
                by_name[name], first_in[name] = chain, sequence
            elif not by_name[name].same_names(chain):
                raise ValueError(f"chain {name} has different atoms or residues in {first_in[name]} and {sequence}")
    return by_name


def main() -> None:
    import argparse

    from md_dataloaders.format.ragged_array import load_ragged_array_shards
    from md_dataloaders.sources import SOURCES, load_topology
    from md_dataloaders.sources.simulations import load_simulations

    parser = argparse.ArgumentParser(description="Fill a build's preprocessing cache from the release's PDBs.")
    parser.add_argument("--source", required=True, choices=tuple(SOURCES))
    parser.add_argument("--build", required=True, type=Path, help="the build's directory")
    parser.add_argument("--pdb-root", required=True, type=Path, help="the release's root (holds pdbs/)")
    parser.add_argument("--cache-dir", type=Path, default=None, help=f"default: <build>/{CACHE_DIR}")
    parser.add_argument("--workers", type=int, default=0, help="processes reading the PDBs (0: this one)")
    args = parser.parse_args()
    shards = load_ragged_array_shards(args.build)
    simulations = load_simulations(shards)
    source = SOURCES[args.source]
    topology = load_topology(source, shards, simulations, args.pdb_root, cache_dir=args.cache_dir, workers=args.workers)
    print(
        f"{args.cache_dir or args.build / CACHE_DIR}: {len(topology.sequences)} systems of {len(topology.chains)} "
        f"chains, up to {int(topology.system_atoms.max())} atoms / {int(topology.system_residues.max())} residues, "
        f"{int((topology.system_chains[:, 1] >= 0).sum())} with two chains"
    )


if __name__ == "__main__":
    main()
