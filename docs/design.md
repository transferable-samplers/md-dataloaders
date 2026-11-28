# Design

This page describes how the parts of the library fit together: the shard format, the step-keyed streams, the preprocessing cache and the sources. The goal is to make the responsibilities of each part clear and explain the decisions behind them.

## Overview

A dataset goes through three stages, each owned by one part of the package:

1. **Build** — a source's release is packed once into a directory of shuffled shards (`sources/`, `format/`).
2. **Stream** — the shards are walked in an order fixed by the seed and the step, so batch `g` is a pure function of the config and `g` (`streams/`).
3. **Transform** — each sample is composed with its system's encodings, permutations and energy tables, augmented, and padded (`transforms/`, reading the build's preprocessing cache in `cache/`).

`make_train_stream` (`train_stream.py`) is the one call that puts these together from a config.

| Package | Responsibility |
|---|---|
| `sources/` | One subpackage per source: how to open its builds, where its PDBs are, how to pack its release. `packing.py` is the build engine they share. |
| `format/` | The shard format: reading and checking a build's ragged arrays. |
| `streams/` | The step-keyed walk over one build, the mix of several, and the Grain worker pool. |
| `cache/` | A build's preprocessing cache: what is static per chain, computed once from the PDBs. |
| `encodings/`, `permutations/`, `energy/` | What is computed per chain and stored in the cache. See [Encodings](encodings.md), [Permutations](permutations.md) and [Energies](energy.md). |
| `transforms/` | The per-sample transform chain, in its one valid order. |

## Format

A build stores its frames as **ragged arrays**: each shard is a columnar `.npz` holding exactly `K` frames of different atom counts, concatenated without padding in `positions`, with `frame_offsets` marking where each one starts. Per-frame fields (`simulation_id`, `frame`, `temperature`, ...) sit alongside as `(K,)` arrays. Shards are self-describing, so a directory of `.npz` files is all the loader needs.

Frames are shuffled twice:

- **At build time** — every frame of the source is scattered to a random shard and each shard is shuffled, so a shard is already a random sample of the whole dataset.
- **At run time** — each epoch the shards are permuted and dealt to `num_streams` streams, and each shard's frames are drawn in a fresh random order. A batch concatenates a slice of every stream, so it mixes `num_streams` shards.

A shard is read whole, in one sequential read, and only shuffled in memory. Each stream holds about two shards in RAM (the one it is drawing from and the next, loading in the background): with the default 0.25 GB shards, about `0.5 GB x num_streams` per build.

### Why not use an existing format?

The design is built around a few constraints:
1. There is more data than fits in memory.
2. We typically train by chaining short SLURM jobs, so anything that copies large amounts of data before training begins adds overhead to every job.
3. Many clusters have HDD filesystems that, to the best of our knowledge, do not support random access over 500GB+ directories without a prompt sysadmin complaint.

### Why not use WebDataset?

WebDataset packs each entry of a `.tar` file to the nearest 512 bytes, with a 512 byte header. The smallest frames here are only 60 bytes, so the overhead is very large. This can be avoided by packing many frames into single entries, however at that point the entry / shard distinction only adds complexity, so why not have the frames occupy the full shard?

## Streams

Nothing about a stream is stateful: the shard layout of an epoch, the order of the frames within a shard and each sample's random generator are all keyed by the seed and by where the sample sits (epoch, shard, index in the shard). This is what makes batch `g` a function of `g` alone:

- **Resuming** is `stream.batches(start_step=g)`, with no iterator state to checkpoint.
- **Augmentations replay** on a resume, since a sample's generator does not depend on what was drawn before it.
- **Workers only split the streams between them**, so the batches are the same for any `num_workers` that divides every build's `num_streams`.

A mix holds batch `g` of each of its builds, so the proportions are exact in every batch, and a small build simply cycles through more epochs than a large one.

## Preprocessing cache

Everything static about a system (its encodings, permutations and force-field parameters) is computed from its PDB once and stored **per chain** in the build's `preprocessing_cache/` directory. A sample's system is then composed from its chains at run time, in the transform workers. A dimer is its two chains joined, so both chain orders come from the same two entries.

The cache is filled the first time a stream is made from a build (the PDBs are downloaded if missing), or ahead of time:

```bash
python -m md_dataloaders.cache --source replixdb --build /path/to/build --pdb-root /path/to/release
```

Each cache file carries a version and a hash of the tables it was computed from, so a file left by older code is recomputed, never read.

## Sources

A source is one record (`md_dataloaders.sources.Source`): how to open one of its builds, how a system's name splits into chains, where the PDBs of a build's systems are and, if it has them, its held-out systems. Every other module reads the record instead of naming a source, so adding one touches nothing else. See [Contributing](contributing.md#adding-a-source).
