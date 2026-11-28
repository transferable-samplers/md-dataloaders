"""A small dataset to start training on within minutes: ReplixDB small, the systems of at most two amino acids.

:func:`quickstart_datasets` builds it the first time it is called (a 5.7 GB download, deleted after use, for a 2.2 GB
build of 4.4M frames: monomers and 1 + 1 dimers under both force fields) and returns the ``datasets`` config for
:func:`md_dataloaders.train_stream.make_train_stream`. Full-size builds are made with ``scripts/build_dataset.sh``.
"""

import logging
from pathlib import Path
from typing import Any

from md_dataloaders.paths import builds_root
from md_dataloaders.sources.replixdb import dataset_name

QUICKSTART_SET, QUICKSTART_MAX_RESIDUES = "small", 2
# the build script's defaults for everything else
QUICKSTART_NAME = dataset_name(
    {"set": QUICKSTART_SET, "burn_in": 0.1, "tilt": 8.0, "max_residues": QUICKSTART_MAX_RESIDUES}
)

logger = logging.getLogger(__name__)


def quickstart_datasets(
    batch_size: int = 256, num_streams: int = 8, workers: int = 4, root: str | Path | None = None
) -> dict[str, dict[str, Any]]:
    """The ``datasets`` config of the quickstart build, building it first if it is not there.

    Args:
        batch_size: Its samples in every batch.
        num_streams: Its shards mixed in every batch (the build has 9; must divide ``batch_size``).
        workers: Processes building it, if it has to be built (about 2 GB of RAM each).
        root: The directory holding the builds; default :func:`md_dataloaders.paths.builds_root`.

    Raises:
        ImportError: The build is missing and h5py is not installed (the ``preprocessing`` extra).
        RuntimeError: The build failed, or ``root`` is left to its default and
            :func:`md_dataloaders.paths.data_root` has none.
    """
    builds = builds_root() if root is None else Path(root)
    if not (builds / QUICKSTART_NAME / "simulations.json").exists():
        try:
            from md_dataloaders.sources.replixdb import build
        except ImportError as error:
            raise ImportError(
                "building the quickstart dataset needs h5py: pip install 'md-dataloaders[preprocessing]'"
            ) from error
        logger.warning(
            f"building {builds / QUICKSTART_NAME} (a 5.7 GB download, a 2.2 GB build): about 15 minutes, once"
        )
        # the release's files are downloaded whole into the work directory (reading their headers over the network
        # takes longer than the download) and removed with it when the build is done
        work = builds / f".{QUICKSTART_NAME}.work"
        args = ["run", build.HUB_ROOT, QUICKSTART_SET, str(builds), "--max-residues", str(QUICKSTART_MAX_RESIDUES)]
        args += ["--work", str(work), "--keep-downloads", str(work / "downloads"), "--workers", str(workers)]
        try:
            build.main(args)
        except SystemExit as error:  # the build script's way of failing
            raise RuntimeError(f"building {QUICKSTART_NAME} failed: {error}") from error
    entry: dict[str, Any] = {"source": "replixdb", "batch_size": batch_size, "num_streams": num_streams}
    if root is not None:
        entry["root"] = builds
    return {QUICKSTART_NAME: entry}
