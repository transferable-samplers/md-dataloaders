"""The PDB atom and residue names of a topology, as ids of :mod:`.vocab`, and their cache types."""

from collections.abc import Collection, Sequence

import numpy as np

from md_dataloaders.cache.store import CacheType, ragged_int16
from md_dataloaders.encodings.vocab import (
    AA_TYPE,
    ATOM_TYPE,
    C_TERMINAL_OFFSET,
    CAP_TYPE,
    N_TERMINAL_OFFSET,
    vocab_hash,
)
from md_dataloaders.topology.read import Topology


def atom_type_of(atom_name: str) -> int:
    """The id of ``atom_name``.

    Raises:
        KeyError: The name is not in :data:`md_dataloaders.encodings.vocab.ATOM_NAMES`.
    """
    if atom_name not in ATOM_TYPE:
        raise KeyError(f"atom name {atom_name!r} is not in the atom vocabulary (append it to vocab.ATOM_NAMES)")
    return ATOM_TYPE[atom_name]


def aa_type_of(residue_name: str, atom_names: Collection[str]) -> int:
    """The id of a residue named ``residue_name`` with atoms ``atom_names``.

    A capping group has its own id; an amino acid's is shifted for a free N-terminus (it has ``H2``, the second amine
    hydrogen: glycine's alpha hydrogens are ``HA2`` / ``HA3``) or a free C-terminus (it has ``OXT``).

    Raises:
        KeyError: The residue name is in neither table.
        ValueError: Both termini are free (a lone uncapped amino acid): it has no id.
    """
    if residue_name in CAP_TYPE:
        return CAP_TYPE[residue_name]
    if residue_name not in AA_TYPE:
        raise KeyError(f"residue name {residue_name!r} is not in the residue vocabulary")
    n_free, c_free = "H2" in atom_names, "OXT" in atom_names
    if n_free and c_free:
        raise ValueError(f"{residue_name} has both termini free (a lone uncapped amino acid): no aa_type is defined")
    return AA_TYPE[residue_name] + n_free * N_TERMINAL_OFFSET + c_free * C_TERMINAL_OFFSET


def encode(topology: Topology) -> dict[str, np.ndarray]:
    """``atom_type`` ``(atoms,)`` and ``residue_type`` ``(residues,)`` of ``topology``, int16."""
    names_of: list[set[str]] = [set() for _ in range(topology.num_residues)]
    for name, residue in zip(topology.atom_name, topology.atom_residue.tolist(), strict=True):
        names_of[residue].add(name)
    return {
        "atom_type": np.array([atom_type_of(name) for name in topology.atom_name], dtype=np.int16),
        "residue_type": np.array(
            [aa_type_of(name, names) for name, names in zip(topology.residue_name, names_of, strict=True)],
            dtype=np.int16,
        ),
    }


def _atom_type(chains: Sequence[Topology]) -> dict[str, np.ndarray]:
    return {"values": ragged_int16([encode(t)["atom_type"] for t in chains])}


def _residue_type(chains: Sequence[Topology]) -> dict[str, np.ndarray]:
    return {"values": ragged_int16([encode(t)["residue_type"] for t in chains])}


# ``atom_type``: ``values`` int16, ragged over atoms. ``residue_type``: ``values`` int16, ragged over residues.
CACHE_TYPES = (
    CacheType("atom_type", 2, vocab_hash, _atom_type),
    CacheType("residue_type", 2, vocab_hash, _residue_type),
)
