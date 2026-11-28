# MD Dataloaders

So you want random dataloading over a billion molecular dynamics frames? You're in the right place!

A library for **deterministic, resumable training streams of molecular dynamics frames**, with encodings, augmentations, and mixed-batch force field evaluations built in!

MD datasets are released on different platforms and in different formats, typically as time ordered trajectories. Training wants something else: random batches over every frame, often from a mix of datasets, with more data than fits in memory. `md-dataloaders` packs each dataset once into shuffled shards, and from then on a batch is a pure function of the config and the step.

?> For how the shards, streams and transforms fit together, and the reasons behind the format, see [Design](design.md)!

## Quickstart

```bash
# Clone repo
git clone https://github.com/transferable-samplers/md-dataloaders.git
cd md-dataloaders

# Create and activate a virtual environment
uv venv .venv --python=3.12
source .venv/bin/activate

# Install in editable mode
uv pip install -e '.[preprocessing]'

# Where the builds and releases live
export MD_DATALOADERS_ROOT=/path/to/scratch/md-dataloaders
```

Then draw your first batch!

```python
from md_dataloaders import make_train_stream, quickstart_datasets

if __name__ == "__main__":  # the loader's workers are spawned processes
    stream = make_train_stream(
        datasets=quickstart_datasets(),  # a small dataset, built the first time (see below)
        transform={
            "normalization_std": 0.5,  # nm
            "padding": {"max_atoms": 72, "max_residues": 6},
            "return_permutations": ["n2c.n2c_residue-by-residue_standard"],
        },
        seed=0,
        num_workers=4,
    )

    for batch in stream.batches(start_step=0):
        ...
```

`quickstart_datasets()` is the part of [ReplixDB](https://huggingface.co/datasets/transferable-samplers/ReplixDB) small with at most two amino acids per system: 4.4M frames of 4,187 simulations, monomers and dimers. The first call downloads 5.7 GB and packs it into a 2.2 GB build under `$MD_DATALOADERS_ROOT/builds/` (about 15 minutes); after that it returns at once.

> If `MD_DATALOADERS_ROOT` is not set, `$SCRATCH/md-dataloaders` is used.

For mixing datasets, resuming, the batch and its transformations, see [Usage](usage.md). For the full-size datasets, see [Building Datasets](building-datasets.md). For development setup, tests, and adding a source, see [Contributing](contributing.md).

## Datasets

Two sources are supported, both hosted on Hugging Face.
- [ManyPeptidesMD](https://huggingface.co/datasets/transferable-samplers/many-peptides-md) (`manypeptides`)
- [ReplixDB](https://huggingface.co/datasets/transferable-samplers/ReplixDB) (`replixdb`)

## License

This repository is licensed under the Apache License 2.0 (see [LICENSE](https://github.com/transferable-samplers/md-dataloaders/blob/main/LICENSE)).
