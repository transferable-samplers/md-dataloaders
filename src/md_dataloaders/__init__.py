"""Deterministic, resumable training streams of molecular dynamics frames.

:func:`make_train_stream` turns a config of builds into batches; :func:`quickstart_datasets` gives a small build to
start on. :func:`get_reference_data` is a held-out system and :func:`system_from_pdb` any system from its PDB.
"""

from importlib.metadata import PackageNotFoundError, version

from md_dataloaders.quickstart import quickstart_datasets
from md_dataloaders.reference import ReferenceData, get_reference_data, reference_sequences
from md_dataloaders.train_stream import TrainStream, make_train_stream
from md_dataloaders.transforms import system_from_pdb

try:
    __version__ = version("md-dataloaders")
except PackageNotFoundError:  # a source checkout that is not installed
    __version__ = "0+unknown"

__all__ = [
    "ReferenceData",
    "TrainStream",
    "__version__",
    "get_reference_data",
    "make_train_stream",
    "quickstart_datasets",
    "reference_sequences",
    "system_from_pdb",
]
