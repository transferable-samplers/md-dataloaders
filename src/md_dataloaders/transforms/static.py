"""The transforms that compose a sample's static attributes from its chains (the build's preprocessing cache).

A sample's system is row ``seq_idx`` of build ``source_idx`` (the mixed step stream's; 0 without one); its chains are
rows of that build's :class:`md_dataloaders.cache.topology.BuildTopology`. A system's attributes are its chains'
concatenated in the order the sample presents them: the build's, or the other one after :class:`ShuffleChains`.
Everything comes out int32.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from md_dataloaders.cache.topology import BuildTopology
from md_dataloaders.permutations.by_residue import (
    ATOM_KEYS,
    DIRECTION_KEYS,
    FLIP_SUFFIX,
    LOCAL_KEYS,
    atom_permutation,
    residue_permutation,
)
from md_dataloaders.transforms.compose import CHAIN_SWAP, merge


def _chains(topologies: tuple[BuildTopology, ...], sample: dict[str, Any]) -> tuple[BuildTopology, list[int]]:
    """The sample's build and the rows of its chains, in the order the sample presents them."""
    topology = topologies[int(sample.get("source_idx", 0))]
    rows = topology.chain_rows(int(sample["seq_idx"]))
    return topology, rows[::-1] if bool(sample.get(CHAIN_SWAP, False)) else rows


def _require(topologies: tuple[BuildTopology, ...], *types: str) -> None:
    for topology in topologies:
        topology.require(*types)


@dataclass(frozen=True, eq=False)
class ShuffleChains:
    """Chain-order augmentation: present a two-chain system's chains in a uniformly drawn order.

    Reorders ``x`` and records the draw as ``chain_swap`` (0-d bool), which :class:`ComposeEncodings` and
    :class:`ComposePermutations` (after it in the chain) follow. A one-chain system is untouched and draws nothing.
    Without this step chains stay in the build's order.
    """

    topologies: tuple[BuildTopology, ...]

    def __call__(self, sample: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        """Transform ``sample`` (``rng``: the sample's generator)."""
        topology, rows = _chains(self.topologies, sample)
        swap = len(rows) == 2 and bool(rng.integers(2))
        out = {**sample, CHAIN_SWAP: np.asarray(swap)}
        if swap:
            first = int(topology.atom_offsets[rows[0] + 1] - topology.atom_offsets[rows[0]])
            out["x"] = np.concatenate([sample["x"][first:], sample["x"][:first]])
        return out


@dataclass(frozen=True, eq=False)
class ComposeEncodings:
    """The system's unpadded encodings, from its chains'.

    ``atom.encodings``: ``atom_type`` (:data:`md_dataloaders.encodings.vocab.ATOM_TYPE`), ``residue_idx`` (the atom's
    residue in the system, 1-based: indexes the residue level), ``residue_idx_in_chain`` (the atom's residue in its
    chain, 1-based) and ``atom_idx_in_chain`` (the atom's place in its chain, 1-based). ``residue.encodings``: ``aa_type`` (:func:`md_dataloaders.encodings.names.aa_type_of`),
    ``chain_idx`` (the residue's chain as presented, 1-based), ``global_num_residues`` (the system's residue count, on
    every residue) and ``chain_num_residues`` (its chain's residue count). Reads the cache types ``atom_type``,
    ``atom_residue`` and ``residue_type``.
    """

    topologies: tuple[BuildTopology, ...]

    def __post_init__(self) -> None:
        _require(self.topologies, "atom_type", "atom_residue", "residue_type")

    def __call__(self, sample: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        """Transform ``sample`` (``rng``: the sample's generator)."""
        topology, rows = _chains(self.topologies, sample)
        atom_offsets, residue_offsets, arrays = topology.atom_offsets, topology.residue_offsets, topology.arrays
        atom_type, residue_idx, residue_idx_in_chain, atom_idx_in_chain = [], [], [], []
        aa_type, chain_idx, chain_num_residues = [], [], []
        first_residue = 0
        for position, row in enumerate(rows):
            atoms = slice(int(atom_offsets[row]), int(atom_offsets[row + 1]))
            residues = slice(int(residue_offsets[row]), int(residue_offsets[row + 1]))
            num_residues = residues.stop - residues.start
            atom_type.append(arrays["atom_type"]["values"][atoms])
            in_chain = arrays["atom_residue"]["values"][atoms].astype(np.int32) + np.int32(1)
            residue_idx_in_chain.append(in_chain)
            residue_idx.append(in_chain + np.int32(first_residue))
            atom_idx_in_chain.append(np.arange(1, atoms.stop - atoms.start + 1, dtype=np.int32))
            aa_type.append(arrays["residue_type"]["values"][residues])
            chain_idx.append(np.full(num_residues, position + 1, np.int32))
            chain_num_residues.append(np.full(num_residues, num_residues, np.int32))
            first_residue += num_residues
        encodings = {
            "atom": {
                "atom_type": np.concatenate(atom_type).astype(np.int32),
                "residue_idx": np.concatenate(residue_idx),
                "residue_idx_in_chain": np.concatenate(residue_idx_in_chain),
                "atom_idx_in_chain": np.concatenate(atom_idx_in_chain),
            },
            "residue": {
                "aa_type": np.concatenate(aa_type).astype(np.int32),
                "chain_idx": np.concatenate(chain_idx),
                "global_num_residues": np.full(first_residue, first_residue, np.int32),
                "chain_num_residues": np.concatenate(chain_num_residues),
            },
        }
        return merge(sample, encodings, "encodings")


def parse_atom_key(key: str) -> tuple[tuple[str, ...], str, str, bool]:
    """``(directions, global type, variant, flipped)`` of an atom permutation key.

    Raises:
        ValueError: ``key`` is not one of the :data:`md_dataloaders.permutations.by_residue.ATOM_KEYS` or its flip.
    """
    flipped = key.endswith(FLIP_SUFFIX)
    base = key.removesuffix(FLIP_SUFFIX)
    if base not in ATOM_KEYS:
        raise ValueError(f"{key!r} is not an atom permutation key: choose from {ATOM_KEYS}, or one with {FLIP_SUFFIX}")
    directions, global_type, variant = base.split("_")
    return tuple(directions.split(".")), global_type, variant, flipped


@dataclass(frozen=True, eq=False)
class ComposePermutations:
    """The system's unpadded permutations, from its chains' orders.

    ``atom.permutations``: the ``atom_keys`` asked for, each ``<d0>.<d1>_<global type>_<variant>`` with an optional
    ``_flip`` (its reverse); ``d0`` / ``d1`` are the directions the first / second presented chain is read in.
    ``residue.permutations``: the four ``<d0>.<d1>``. Reads the cache type ``permutations``.
    """

    topologies: tuple[BuildTopology, ...]
    atom_keys: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "atom_keys", tuple(self.atom_keys))
        for key in self.atom_keys:
            parse_atom_key(key)
        _require(self.topologies, "permutations")

    def __call__(self, sample: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        """Transform ``sample`` (``rng``: the sample's generator)."""
        topology, rows = _chains(self.topologies, sample)
        stored = topology.arrays["permutations"]
        spans = [slice(int(topology.atom_offsets[row]), int(topology.atom_offsets[row + 1])) for row in rows]
        chains = [{key: stored[key][span] for key in LOCAL_KEYS} for span in spans]
        heads = [int(stored["heads"][row]) for row in rows]
        atom = {}
        for key in self.atom_keys:
            directions, global_type, variant, flipped = parse_atom_key(key)
            permutation = atom_permutation(chains, heads, directions, global_type, variant)
            atom[key] = permutation[::-1].copy() if flipped else permutation
        sizes = [int(topology.residue_offsets[row + 1] - topology.residue_offsets[row]) for row in rows]
        residue = {key: residue_permutation(sizes, key.split(".")) for key in DIRECTION_KEYS}
        return merge(sample, {"atom": atom, "residue": residue}, "permutations")


@dataclass(frozen=True, eq=False)
class EnergyTables:
    """The system's replix tables, from its chains' energy parameters in the order the sample presents them.

    ``energy_tables``: replix per-atom tables (numpy, no leading system axis) of the system for ``spec``, the stream's
    (:func:`md_dataloaders.energy.params.energy_spec`): its chains' cached tables under its
    ``attributes.simulation_cfg_idx`` joined in the sample's order (:func:`md_dataloaders.energy.params.system_tables`),
    with its ``attributes.com_r0_nm`` restraint (0: none). Stacked into a batch and through ``rx.pair_tables``, they
    are the tables of ``spec``'s functions
    (``rx.make_energy_and_force_fn(spec)(rx.pair_tables(spec, batch["energy_tables"]), positions)``), row ``i``
    sample ``i``.
    ``params[k]``: build ``k``'s parameters by configuration index
    (:func:`md_dataloaders.energy.params.load_energy_params`).
    """

    topologies: tuple[BuildTopology, ...]
    params: tuple[dict[int, Any], ...] = field(repr=False)
    spec: Any

    def __call__(self, sample: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        """Transform ``sample`` (``rng``: the sample's generator)."""
        from md_dataloaders.energy.params import system_tables

        source_idx = int(sample.get("source_idx", 0))
        _, rows = _chains(self.topologies, sample)
        by_cfg = self.params[source_idx]
        attributes = sample["attributes"]
        cfg = int(attributes["simulation_cfg_idx"])
        if cfg not in by_cfg:
            raise ValueError(f"{sample.get('sequence', '?')}: no energy parameters for configuration {cfg}")
        com_r0_nm = float(attributes["com_r0_nm"]) or np.nan  # replix: NaN for no restraint
        return {**sample, "energy_tables": system_tables(self.spec, by_cfg[cfg], rows, com_r0_nm)}
