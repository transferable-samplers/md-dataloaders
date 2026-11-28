"""The atom and residue vocabularies: hand-written tables, id 0 is padding.

An atom's id is its PDB atom name as :func:`md_dataloaders.topology.read.read_topology` reports it (OpenMM's reading:
a free N-terminus is ``H`` / ``H2`` / ``H3``, a capping group's methyl hydrogens ``H1`` / ``H2`` / ``H3``). Nothing is
merged or stripped: ``HB2`` and ``HB3`` are two ids, as are ``OD1`` and ``OD2``. A name is unique within its residue,
so a residue's position and an atom id identify an atom.

A residue's id is its PDB residue name, shifted for a free terminus (as Amber's ``NALA`` / ``CALA``), or its capping
group (the PDB names: the amide cap is ``NH2``, Amber's ``NHE``).

Both tables are append-only: a new name goes at the end, so the ids of a trained model never shift.
:data:`ATOM_NAMES` was written in alphabetical order (its first :data:`NUM_SORTED_ATOM_NAMES` names).
"""

import hashlib

ATOM_NAMES: tuple[str, ...] = (
    "C", "CA", "CB", "CD", "CD1", "CD2", "CE", "CE1", "CE2", "CE3", "CG", "CG1", "CG2", "CH2", "CH3", "CZ", "CZ2",
    "CZ3", "H", "H1", "H2", "H3", "HA", "HA2", "HA3", "HB", "HB1", "HB2", "HB3", "HD1", "HD11", "HD12", "HD13", "HD2",
    "HD21", "HD22", "HD23", "HD3", "HE", "HE1", "HE2", "HE21", "HE22", "HE3", "HG", "HG1", "HG11", "HG12", "HG13",
    "HG2", "HG21", "HG22", "HG23", "HG3", "HH", "HH11", "HH12", "HH2", "HH21", "HH22", "HN1", "HN2", "HZ", "HZ1",
    "HZ2", "HZ3", "N", "ND1", "ND2", "NE", "NE1", "NE2", "NH1", "NH2", "NZ", "O", "OD1", "OD2", "OE1", "OE2", "OG",
    "OG1", "OH", "OXT", "SD", "SG",
)  # fmt: skip
NUM_SORTED_ATOM_NAMES = 86
ATOM_TYPE: dict[str, int] = {name: i + 1 for i, name in enumerate(ATOM_NAMES)}
NUM_ATOM_TYPES = len(ATOM_NAMES)  # atom_type runs 1..NUM_ATOM_TYPES (0: padding)

AA_NAMES: tuple[str, ...] = (
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
    "THR", "TRP", "TYR", "VAL",
)  # fmt: skip
AA_TYPE: dict[str, int] = {name: i + 1 for i, name in enumerate(AA_NAMES)}
NUM_STANDARD_AA_TYPES = len(AA_NAMES)
N_TERMINAL_OFFSET = NUM_STANDARD_AA_TYPES  # free N-terminus: 21..40
C_TERMINAL_OFFSET = 2 * NUM_STANDARD_AA_TYPES  # free C-terminus: 41..60
CAP_TYPE: dict[str, int] = {"ACE": 61, "NH2": 62, "NME": 63}
NUM_AA_TYPES = 63  # aa_type runs 1..NUM_AA_TYPES (0: padding)


def vocab_hash() -> str:
    """Hash of both tables: a cache of ids written under other tables is stale."""
    payload = "|".join([",".join(ATOM_NAMES), ",".join(AA_NAMES), repr(sorted(CAP_TYPE.items()))])
    return hashlib.sha1(payload.encode(), usedforsecurity=False).hexdigest()[:16]
