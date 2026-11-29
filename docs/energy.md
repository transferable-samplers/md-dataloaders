# Energies with Replix

[Replix](https://github.com/transferable-samplers/replix) is a JAX implementation of the force fields the datasets were simulated with. `md-dataloaders` does not evaluate anything itself: it hands the tables Replix expects as input, so every sample can carry the exact potential it was drawn from.

Replix comes with the `energy` extra:

```bash
uv pip install -e '.[preprocessing,energy]'
```

Enable it by adding `energy_tables` to the transform:

```python
transform = {
    ...,
    "energy_tables": {"dtype": "float64"},  # Replix's dtype ("float32", "mixed" or "float64") and pair_mode
}
```

Each batch then carries `batch["energy_tables"]`, with row `i` the tables of sample `i`'s system, and the stream carries `stream.energy_spec`, one Replix spec that every system of the stream fits.

> The first run builds each chain's parameters from the PDBs and stores them in the build's preprocessing cache. Pass `topology_workers` to do this in parallel.

## Energies and forces

```python
import jax
import replix as rx

jax.config.update("jax_enable_x64", True)  # for dtype "float64" or "mixed"

spec = stream.energy_spec
energy_and_force = rx.make_energy_and_force_fn(spec)  # or make_energy_fn / make_force_fn for one of them

for batch in stream.batches(start_step):
    tables = rx.pair_tables(spec, batch["energy_tables"])  # onto the device, pair matrices formed
    x_nm = batch["x"] * stream.normalization_std
    energy, forces = energy_and_force(tables, x_nm)  # kJ/mol (B,), kJ/mol/nm (B, max_atoms, 3)
```

- **Padding atoms need no masking.** Replix moves them out of the way itself, and their forces come back as zero.
- **One compilation covers every batch**, because every system fits the spec.
- **Chain order is respected.** With `shuffle_chains`, a sample's tables follow the order its chains are presented in.

For reduced energies, divide by each sample's own temperature. ReplixDB frames come from several REMD temperatures, so `T` is not a single constant:

```python
reduced_energy = energy / (rx.KB * batch["attributes"]["temperature"])
```

## Running MD

`rx.make_md` takes the same spec and tables, so a batch can be propagated directly:

```python
md = rx.make_md(spec, timestep_fs=1.0, n_steps=1000, steps_per_frame=100)  # compiled once per spec

batch = next(stream.batches(start_step))
tables = rx.pair_tables(spec, batch["energy_tables"])
x_nm = batch["x"] * stream.normalization_std
keys = jax.random.split(jax.random.PRNGKey(0), len(x_nm))  # one key per run

state = md.init(tables, x_nm, batch["attributes"]["temperature"], keys)  # Maxwell-Boltzmann velocities at each run's T
state, records = md.run(tables, state)                     # 1000 steps, 10 frames recorded on the device
# state.positions (B, max_atoms, 3) nm, state.potential (B,) kJ/mol
# records["positions"] (10, B, max_atoms, 3), records["potential"] (10, B)
```

> No X-H bond constraints are applied.

## Reference systems

A reference system carries its own parameters, from which a spec for that system alone is made:

```python
from md_dataloaders import get_reference_data, reference_sequences

sequence = reference_sequences("manypeptides", "test")[0]
reference = get_reference_data(
    "manypeptides", "test", sequence, normalization_std=0.5, return_permutations=False, return_table_parts=True
)

spec = rx.make_spec([reference.table_parts], "float64", atom_multiple=1)
tables = rx.pair_tables(spec, rx.make_atom_tables(spec, [reference.table_parts]))
energy, forces = rx.make_energy_and_force_fn(spec)(tables, reference.x * reference.normalization_std)
```

## Things to know

- **No mixing of potentials parameterizations.** ManyPeptidesMD (ff14SB/OBC1) and ReplixDB (GBNeck2) have potentials of different forms and cannot share a stream with `energy_tables` on; `make_train_stream` raises an error. ReplixDB's two force fields can share a stream.
- **Placement.** `rx.pair_tables` puts the tables on the default device. For a sharded train step, shard the per-atom tables along the batch axis as the batch itself is sharded.
- **Startup cost.** The spec needs the largest table sizes over every system of the stream. They are computed once per build and kept in its preprocessing cache, so only the first run pays for it.
