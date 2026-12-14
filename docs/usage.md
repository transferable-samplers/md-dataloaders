# Usage

> If you haven't already, follow the [Quickstart](README.md#quickstart) to install the library and draw a first batch.

## Datasets

Each source is packed once into a **build**: a directory of equal-size, pre-shuffled `.npz` shards, read whole and sequentially (see [Design](design.md#format) for the layout and the rationale behind it). Large builds can take hours, so we recommend they are made ahead of training with a script (see [Building Datasets](building-datasets.md)).

A stream is made from builds by name:

```python
datasets = {
    "replixdb-remd-small-burn0p1-tilt8-frames": {"source": "replixdb", "batch_size": 1024, "num_streams": 16},
}
```

`make_train_stream` never downloads or builds trajectories: a build that is not there is an error. Each of a build's streams holds about two shards (0.25 GB each) in memory, so a build costs about `0.5 GB x num_streams`: 8 GB at 16 streams.

> Builds are looked for under `$MD_DATALOADERS_ROOT/builds/`. A dataset entry may give its own `root` instead.

### Mixing datasets

Several builds can be mixed at fixed per-batch quotas, including builds of different sources:

```python
datasets = {
    "manypeptides-frames": {"source": "manypeptides", "batch_size": 256, "num_streams": 8},
    "replixdb-remd-small-burn0p1-tilt8-frames": {"source": "replixdb", "batch_size": 768, "num_streams": 16},
}
```

Every batch then holds exactly 256 and 768 samples of each. A build's position in the mix is its `source_idx`.

### Resuming

Batch `g` is a pure function of the config, the seed and `g`, augmentations included. To resume, pass the step:

```python
for batch in stream.batches(start_step=g):
    ...
```

`num_workers` does not change the batches, provided it divides every build's `num_streams`. `stream.fingerprints` hashes everything the batches depend on, to store with a checkpoint and compare on resume.

?> For multi-host training pass `host_index=jax.process_index()` and `host_count=jax.process_count()`. Each `batch_size` is over all hosts.

## The Batch

A batch is a nested dict of numpy arrays, every leaf with the sample as its leading axis. Converting to JAX or torch is the caller's job.

| Key | Shape | Description |
|---|---|---|
| `x` | `(B, max_atoms, 3)` | Positions: centred, divided by `normalization_std`, zero on padding atoms. |
| `source_idx` | `(B,)` | The sample's build, by position in the mix. |
| `seq_idx` | `(B,)` | The sample's system, an index into `stream.topologies[source_idx].sequences`. |
| `atom.mask` | `(B, max_atoms)` | True on real atoms. |
| `residue.mask` | `(B, max_residues)` | True on real residues. Present with encodings or permutations. |
| `attributes` | `(B,)` each | The conditions the sample was simulated and augmented under (below). |

`x * stream.normalization_std` gives positions in nm.

`batch["attributes"]` holds one value per sample, never padded: what a model may condition on, and what the physics needs (reduced energies, the potential).

| Key | Dtype | Description |
|---|---|---|
| `temperature` | float32 | Simulation temperature in K. |
| `frame` | int32 | The frame's index in its simulation's trajectory (ReplixDB: within its replica, counted from the start, burn-in included). |
| `simulation_cfg_idx` | int16 | The force field and settings the frame was simulated with, an index into `md_dataloaders.simulation_cfgs.SIMULATION_CFGS` (below). |
| `com_r0_nm` | float32 | Radius of a dimer's centre-of-mass restraint in nm. 0 without one (a monomer). |
| `num_chains` | int32 | The system's chain count: 1 or 2. |
| `noise_scale` | float32 | Only with `atom_noise_max_nm`: the scale of the coordinate noise in nm. |
| `box_fallback` | bool | Only with `box_constraint`: True on a frame that fit no rotation into the box (see below). |

Their extent over a source's sets, for a model to check its own embedding bounds against, is its `AttributeRanges` (`SOURCES[name].attribute_ranges`: `temperature_k`, `frame_max`, `com_r0_max_nm`, `max_chains`; declared, not checked by the build), and its sets' largest frames its `SetSizes` (`SOURCES[name].set_sizes[set]`: `max_atoms`, `max_residues`, for padding). `simulation_cfg_idx` is below `len(SIMULATION_CFGS)` and `num_chains` at most `md_dataloaders.permutations.by_residue.MAX_CHAINS` in every source.

`SIMULATION_CFGS` names the simulation configurations, and `simulation_cfg_idx` is an entry's index. It is append only, so an index keeps its meaning:

| Index | Name | Simulated with |
|---|---|---|
| 0 | `manypeptides` | ManyPeptidesMD: ff14SB with OBC1 implicit solvent, 310 K. |
| 1 | `replixdb-ff14sbonlysc-short` | ReplixDB force field `ff14sbonlysc`, systems of up to 24 amino acids. |
| 2 | `replixdb-gb99dms-short` | ReplixDB force field `gb99dms`, up to 24 amino acids. |
| 3 | `replixdb-ff14sbonlysc-long` | ReplixDB `ff14sbonlysc`, over 24 amino acids. |
| 4 | `replixdb-gb99dms-long` | ReplixDB `gb99dms`, over 24 amino acids. |

A ReplixDB configuration is `replixdb-<forcefield>-<protocol>`. Systems of more than 24 amino acids (over all their chains) ran the `long` protocol: twice the run, with frames saved half as often. The potential is the same as the `short` one's, but the same `frame` index is twice the simulated time.

The following are optional, each enabled by a `transform` setting and documented on its own page:

| Key | Setting | Description |
|---|---|---|
| `atom.encodings`, `residue.encodings` | `return_encodings` | Atom and residue ids for a model to embed. See [Encodings](encodings.md). |
| `atom.permutations`, `residue.permutations` | `return_permutations` | The orders an autoregressive model reads a system in. See [Permutations](permutations.md). |
| `energy_tables` | `energy_tables` | Force-field tables for Replix: energies, forces and MD. Needs the `energy` extra. See [Energies](energy.md). |

> A dotted key is nested: `atom.mask` is `batch["atom"]["mask"]`.

## Transformations

Each sample is centred and divided by `normalization_std`, and its atom-wise arrays are padded to `max_atoms`. `max_residues` pads only the residue-wise arrays (`residue.mask`, `residue.encodings`, `residue.permutations`). `normalization_std`, `padding` (both `max_atoms` and `max_residues`) and `return_permutations` are required; a setting that is unknown, missing or inconsistent is refused before any data is read. The remaining `transform` settings are random augmentations, applied per sample in one fixed order:

- `shuffle_chains` — present a dimer's two chains in a random order. Encodings, permutations and energy tables follow.
- `roto_translation` — a uniform random rotation, optionally redrawn to fit a box (`box_constraint`), then a translation (`none`, `com_noise` or `box`).
- `atom_noise_max_nm` — Gaussian coordinate noise of scale `U[0, max]` nm, recorded as `attributes.noise_scale`.

A frame that fits no rotation into the box is not dropped (every batch keeps its size, and batch `g` stays a function of `g` alone): it is returned as it best fits, with `batch["attributes"]["box_fallback"]` True, for the training loop to mask. A warning names such systems when the first appears and then at most every 1000 steps.

## Held-out Systems

Validation and test systems come with the same encodings and permutations, unpadded and with no random transform:

```python
from md_dataloaders import get_reference_data, reference_sequences

sequence = reference_sequences("manypeptides", "test")[0]
reference = get_reference_data(
    "manypeptides", "test", sequence, normalization_std=0.5,
    return_permutations=["n2c.n2c_residue-by-residue_standard"],
)
# reference.x (frames, atoms, 3), reference.system, reference.pdb_path, reference.tica
```

For a system outside any dataset, `md_dataloaders.system_from_pdb(pdb_path, temperature, return_permutations)` gives the encodings, permutations, `temperature` and `num_chains` from a PDB alone.

> ReplixDB has no held-out data yet.
