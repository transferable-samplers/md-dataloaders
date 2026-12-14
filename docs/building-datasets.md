# Building Datasets

[`scripts/build_dataset.sh`](https://github.com/transferable-samplers/md-dataloaders/blob/main/scripts/build_dataset.sh) packs either source into a build, downloading the release from the Hub:

```bash
export MD_DATALOADERS_ROOT=/path/to/scratch/md-dataloaders   # builds go to $MD_DATALOADERS_ROOT/builds

# ManyPeptidesMD: every frame of the training trajectories
SOURCE=manypeptides scripts/build_dataset.sh

# ReplixDB: one set (small, medium or large) per build
SOURCE=replixdb SET=small scripts/build_dataset.sh
```

It is one Python command (`python -m md_dataloaders.sources.<source>.build run ...`) with its options read from environment variables; the header of the script lists them all. A rerun continues where the last one stopped. Under Slurm, submit it with `sbatch --wrap` and the resources below.

| Build | Download | Build size | Scratch (`WORK`) |
|---|---|---|---|
| ReplixDB small, `MAX_RESIDUES=2` (the quickstart) | 5.7 GB | 2.2 GB | 2.2 GB |
| ReplixDB small | 597 GB | 201 GB | 201 GB |
| ReplixDB medium | 2500 GB | about a third of it | the same |
| ReplixDB large | 3617 GB | about a third of it | the same |
| ManyPeptidesMD | 527 GB | 580 GB | 580 GB |

The release is downloaded into `$MD_DATALOADERS_ROOT/releases/<source>` (or `DOWNLOAD_DIR`) and kept there, so a rerun, or another build of the same release (a different `TILT`, `BURN_IN` or `MAX_RESIDUES`), downloads nothing. Each worker holds about 2 GB of RAM.

## ReplixDB parameters

A ReplixDB build is named by what it holds, e.g. `replixdb-remd-small-burn0p1-tilt8-frames`:

- `SET` — `small`, `medium` or `large`.
- `BURN_IN` (default 0.1) — the fraction of every replica's frames dropped from its start.
- `TILT` (default 8) — subsamples the hotter rungs of the temperature ladder. The coldest rung keeps every frame and the hottest keeps `1/TILT` of its frames; `TILT=1` keeps every frame; `TILT=inf` keeps only the coldest rung, no sample above the target temperature (`...-tiltinf-frames`).
- `FORCEFIELD` (default both) — only the simulations of one force field (`ff14sbonlysc` or `gb99dms`). Named in the build: `...-tilt8-gb99dms-frames`.
- `MAX_RESIDUES` (default all) — only the systems of at most this many amino acids, over all their chains. Named in the build: `...-tilt8-max2res-frames`. Only the release files it needs are downloaded.

The loader parses the name back and checks it against the shards, so a subset can never load under the full dataset's name.

A build stops on a system larger than its set's declared sizes (`md_dataloaders.sources.replixdb.SET_SIZES`: for `small`, 258 atoms and 10 amino acids; the other sets declare none yet). If a release grows past them, raise them there.

### Builds from before the configurations were renamed

A build records each simulation's configuration by name (see [Usage](usage.md#the-batch)). Builds made before these were named `replixdb-<forcefield>-<protocol>` store the bare force field (`gb99dms`), which loading refuses. The frames are unchanged, so such a build does not need rebuilding, only relabelling in place:

```bash
python -m md_dataloaders.sources.replixdb.relabel $MD_DATALOADERS_ROOT/builds/replixdb-remd-small-burn0p1-tilt8-frames
```

This rewrites the build's `plan.json` and `simulations.json` only, and running it again changes nothing.

The shards themselves are described in [Design](design.md#format).
