"""Where the package keeps its data unless told otherwise.

One root, ``$MD_DATALOADERS_ROOT`` or else ``$SCRATCH/md-dataloaders``:

    <root>/builds/<dataset name>/      ragged-array builds, one directory per dataset name
    <root>/releases/<source>/          a source's release as downloaded (its ``pdbs/``)
"""

import os
from pathlib import Path

ROOT_ENV, SCRATCH_ENV = "MD_DATALOADERS_ROOT", "SCRATCH"


def data_root() -> Path:
    """The package's data root.

    Raises:
        RuntimeError: Neither ``$MD_DATALOADERS_ROOT`` nor ``$SCRATCH`` is set.
    """
    if root := os.environ.get(ROOT_ENV):
        return Path(root)
    if scratch := os.environ.get(SCRATCH_ENV):
        return Path(scratch) / "md-dataloaders"
    raise RuntimeError(f"set ${ROOT_ENV} (or ${SCRATCH_ENV}, for ${SCRATCH_ENV}/md-dataloaders), or pass the path")


def builds_root() -> Path:
    """The directory holding the ragged-array builds."""
    return data_root() / "builds"


def release_root(source: str) -> Path:
    """The directory holding ``source``'s release (``replixdb``, ``manypeptides``)."""
    return data_root() / "releases" / source
