# Permutations

The atom orders an autoregressive model reads a system in, under `batch["atom"]["permutations"]`. A key is `<d0>.<d1>_<global type>_<variant>`:

- `d0` / `d1` — the direction the first / second chain is read in: `n2c` (N- to C-terminus) or `c2n`. A monomer ignores `d1`.
- **global type** — `residue-by-residue` keeps each residue's atoms together; `backbone-first` puts the heavy backbone atoms of every residue first.
- **variant** — `standard`, or `variant` with rings and branches reversed.

Appending `_flip` reverses the order, giving 32 atom permutations in all. `return_permutations` selects them and has no default: a list of keys, `True` for all 32, or `False` for none.

```python
perm = batch["atom"]["permutations"]["n2c.c2n_backbone-first_standard_flip"]  # (B, max_atoms)
```

`batch["residue"]["permutations"]` holds the four `<d0>.<d1>` residue orders. Permutations are padded by continuing the count, so padding atoms always come last.

> Composing all 32 atom permutations takes around 3x the transform time of one. Ask only for those the model uses.

The orders within a residue are defined in `md_dataloaders/permutations/residue_defs.py`.
