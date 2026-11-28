"""ManyPeptidesMD (``transferable-samplers/many-peptides-md``) builds of ragged-array shards.

The shards are :mod:`ragged_array`'s, built by :mod:`.build` from every frame of the training trajectories (one 310 K
trajectory per peptide; no burn-in, the release's trajectories already start equilibrated; val and test are small
enough to load directly, not through these shards: :mod:`.evaluation`): per-sample ``simulation_id`` and ``frame``,
and the constant field ``temperature``; the per-simulation metadata (sequence, simulation configuration) is the
build's ``simulations.json`` (:mod:`md_dataloaders.sources.simulations`).
There is one build, named :data:`DATASET_NAME`.
"""

from pathlib import Path

from md_dataloaders.format.ragged_array import RaggedArrayShards, load_ragged_array_shards

DATASET_NAME = "manypeptides-frames"


def load_manypeptides_dataset(root: str | Path, name: str = DATASET_NAME) -> RaggedArrayShards:
    """The build named ``name`` (:data:`DATASET_NAME`) under ``root``.

    Raises:
        ValueError: ``name`` is not :data:`DATASET_NAME`.
        FileNotFoundError: No such directory (the error lists the dataset names under ``root``).
    """
    if name != DATASET_NAME:
        raise ValueError(f"{name!r} is not a ManyPeptidesMD dataset name: there is one build, {DATASET_NAME!r}")
    path = Path(root) / name
    if not path.is_dir():
        found = sorted(p.name for p in Path(root).glob("manypeptides-*") if p.is_dir())
        raise FileNotFoundError(f"no dataset {name} under {root}; there are {found}")
    return load_ragged_array_shards(path)
