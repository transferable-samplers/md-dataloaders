"""A system's topology as plain arrays, read from its PDB with OpenMM.

OpenMM is imported only by :func:`read_topology`; a :class:`Topology` and everything built from it is numpy.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Topology:
    """Atom names with each atom's residue, residue names with each residue's chain (all 0-based, in file order).

    Atoms are contiguous per residue and residues per chain, in increasing order (:func:`read_topology` checks it).
    """

    atom_name: tuple[str, ...]
    atom_residue: np.ndarray = field(repr=False)  # (atoms,) int64
    residue_name: tuple[str, ...]
    residue_chain: np.ndarray = field(repr=False)  # (residues,) int64

    @property
    def num_atoms(self) -> int:
        """Number of atoms."""
        return len(self.atom_name)

    @property
    def num_residues(self) -> int:
        """Number of residues."""
        return len(self.residue_name)

    @property
    def num_chains(self) -> int:
        """Number of chains."""
        return int(self.residue_chain[-1]) + 1

    def same_names(self, other: "Topology") -> bool:
        """Whether ``other`` has the same atoms, residues and chains."""
        return (
            self.atom_name == other.atom_name
            and self.residue_name == other.residue_name
            and np.array_equal(self.atom_residue, other.atom_residue)
            and np.array_equal(self.residue_chain, other.residue_chain)
        )


def read_topology(path: str | Path) -> Topology:
    """The topology of the PDB at ``path``.

    Names are OpenMM's reading of the file: it renames to the standard PDB names (``HIE`` -> ``HIS``, a free
    N-terminus' ``H1`` -> ``H``).

    Raises:
        ImportError: OpenMM is not installed (it comes with the ``preprocessing`` extra).
        ValueError: The file's atoms are not grouped by residue, or its residues by chain.
    """
    try:
        from openmm.app import PDBFile
    except ImportError as error:
        raise ImportError("reading a PDB needs openmm: pip install 'md-dataloaders[preprocessing]'") from error

    topology = PDBFile(str(path)).topology
    atom_name = tuple(atom.name for atom in topology.atoms())
    atom_residue = np.array([atom.residue.index for atom in topology.atoms()], dtype=np.int64)
    residue_name = tuple(residue.name for residue in topology.residues())
    residue_chain = np.array([residue.chain.index for residue in topology.residues()], dtype=np.int64)
    for what, index in (("atoms by residue", atom_residue), ("residues by chain", residue_chain)):
        if index[0] != 0 or not np.isin(np.diff(index), (0, 1)).all():
            raise ValueError(f"{path}: {what} are not contiguous and in order")
    return Topology(atom_name, atom_residue, residue_name, residue_chain)


def split_chains(topology: Topology) -> list[Topology]:
    """Each chain of ``topology`` as a one-chain topology (its atoms' residues counted from the chain's first)."""
    residue_bounds = np.searchsorted(topology.residue_chain, np.arange(topology.num_chains + 1))
    atom_bounds = np.searchsorted(topology.atom_residue, residue_bounds)
    chains = []
    for c in range(topology.num_chains):
        atoms, residues = slice(atom_bounds[c], atom_bounds[c + 1]), slice(residue_bounds[c], residue_bounds[c + 1])
        chains.append(
            Topology(
                topology.atom_name[atoms],
                topology.atom_residue[atoms] - residue_bounds[c],
                topology.residue_name[residues],
                np.zeros(residue_bounds[c + 1] - residue_bounds[c], np.int64),
            )
        )
    return chains
