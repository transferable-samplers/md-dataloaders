"""ManyPeptidesMD's topology PDBs: one tar per split on the Hub (``pdb_tarfiles/<split>.tar``).

A tar holds ``<split>/<sequence>.pdb``, extracted to ``<root>/pdbs/<split>/``. Every system is one chain, named as the
system: ``H-<sequence>-OH`` in a build (every peptide is a zwitterion), the bare one-letter ``sequence`` in the files.
"""

import tarfile
from collections.abc import Iterator, Sequence
from pathlib import Path

from md_dataloaders.format.ragged_array import RaggedArrayShards
from md_dataloaders.sources.download import fetch_dir
from md_dataloaders.sources.simulations import SimulationsMetadata

N_TERMINUS, C_TERMINUS = "H-", "-OH"  # every peptide of the build is a zwitterion
REPO_ID = "transferable-samplers/many-peptides-md"
PDB_DIR = "pdbs"
PDB_SPLITS = ("train", "val", "test")


def chain_names(sequence: str) -> list[str]:
    """The names of the chains of the system named ``sequence``: itself, its one chain."""
    return [sequence]


def plain_sequence(name: str) -> str:
    """The one-letter sequence of a build name ``H-<sequence>-OH``.

    Raises:
        ValueError: ``name`` is not of that form.
    """
    if not (name.startswith(N_TERMINUS) and name.endswith(C_TERMINUS)):
        raise ValueError(f"{name!r} is not a ManyPeptidesMD build sequence of the form H-<sequence>-OH")
    return name[len(N_TERMINUS) : -len(C_TERMINUS)]


def manypeptides_pdb_path(pdb_root: str | Path, split: str, sequence: str) -> Path:
    """The PDB of the peptide with one-letter ``sequence`` in ``split`` (``train`` / ``val`` / ``test``)."""
    return Path(pdb_root) / PDB_DIR / split / f"{sequence}.pdb"


def _split_members(tar: tarfile.TarFile, split: str) -> Iterator[tarfile.TarInfo]:
    """The tar's members under ``<split>/``, renamed to their path below it."""
    for member in tar:
        head, _, rest = member.name.removeprefix("./").partition("/")
        if head == split and rest:
            member.name = rest
            yield member


def download_manypeptides_pdbs(root: str | Path, splits: Sequence[str] = PDB_SPLITS) -> None:
    """Download and extract the release's PDB tar of every split in ``splits`` under ``root``, skipping those there."""
    for split in splits:

        def fill(tmp: Path, split: str = split) -> None:
            from huggingface_hub import hf_hub_download

            tar_path = hf_hub_download(REPO_ID, f"pdb_tarfiles/{split}.tar", repo_type="dataset", local_dir=str(root))
            with tarfile.open(tar_path) as tar:
                tar.extractall(tmp, members=_split_members(tar, split), filter="data")

        fetch_dir(Path(root) / PDB_DIR / split, fill)


def manypeptides_pdb_paths(
    pdb_root: str | Path, shards: RaggedArrayShards, simulations: SimulationsMetadata
) -> list[list[Path]]:
    """Per sequence of ``simulations`` (in order), its one PDB, downloading the training PDBs if needed."""
    download_manypeptides_pdbs(pdb_root, ["train"])
    return [[manypeptides_pdb_path(pdb_root, "train", plain_sequence(name))] for name in simulations.sequences]
