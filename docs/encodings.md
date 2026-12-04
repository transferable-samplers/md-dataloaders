# Encodings

The atoms and residues of a system as integer ids, for a model to embed. Returned with `return_encodings` (the default). The vocabulary sizes, for the embedding tables, are `md_dataloaders.encodings.vocab.NUM_ATOM_TYPES` (86) and `NUM_AA_TYPES` (63); id 0 is padding, so a table has one more row.

Everything static about a system is computed from its PDB once, cached per chain, and composed into each sample at run time. A dimer is its two chains concatenated, so its encodings always follow the order its chains are presented in.

## Atom encodings

Found under `batch["atom"]["encodings"]`, each `(B, max_atoms)` int32.

| Key | Description |
|---|---|
| `atom_type` | The PDB atom name, 1 to 86. Nothing is merged: `HB2` and `HB3` are two ids. |
| `residue_idx` | The atom's residue in the system, 1-based: the index into the residue level. |
| `residue_idx_in_chain` | The atom's residue in its chain, 1-based. |
| `atom_idx_in_chain` | The atom's place in its chain, 1-based. |

## Residue encodings

Found under `batch["residue"]["encodings"]`, each `(B, max_residues)`.

| Key | Description |
|---|---|
| `aa_type` | The residue name, 1 to 63 (see below). |
| `chain_idx` | The residue's chain, 1-based. |
| `global_num_residues` | The system's residue count, on every residue. |
| `chain_num_residues` | The residue's chain's residue count. |

Per-sample values such as the temperature are not encodings: they are in `batch["attributes"]` (see [Usage](usage.md#the-batch)).

`aa_type` distinguishes the termini, as Amber does with `NALA` / `CALA`:

| Ids | Residue |
|---|---|
| 1 to 20 | The standard amino acids, in alphabetical order of their three-letter codes. |
| 21 to 40 | The same, with a free N-terminus. |
| 41 to 60 | The same, with a free C-terminus. |
| 61, 62, 63 | The capping groups `ACE`, `NH2`, `NME`. |

> Id 0 is padding in every encoding. Both vocabularies (`md_dataloaders/encodings/vocab.py`) are append-only, so the ids of a trained model never shift.
