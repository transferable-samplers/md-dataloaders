"""ReplixDB's topology PDBs: one tar per set on the Hub (``pdbs/pdbs_<set>.tar``).

A tar holds ``<forcefield>/<system>.pdb``: ``forcefield`` is the ``index.csv`` forcefield of the simulation
configuration (:func:`md_dataloaders.sources.replixdb.cfg_forcefield`) and ``system`` the sequence of ``simulations.json``
(``H-A-NH2``; a dimer's chains joined by ``_``, in the PDB's chain order). :func:`download_replixdb_pdbs` extracts a
set's tar to ``<root>/pdbs/<set>/``, and :func:`replixdb_pdb_path` names one system's file there.
"""

import tarfile
from collections.abc import Sequence
from pathlib import Path

from md_dataloaders.format.ragged_array import RaggedArrayShards
from md_dataloaders.simulation_cfgs import SIMULATION_CFGS
from md_dataloaders.sources.download import fetch_dir
from md_dataloaders.sources.replixdb import CHAIN_SEPARATOR, cfg_forcefield
from md_dataloaders.sources.simulations import SimulationsMetadata

REPO_ID = "transferable-samplers/ReplixDB"
PDB_DIR = "pdbs"


def chain_names(sequence: str) -> list[str]:
    """The names of the chains of the system named ``sequence``."""
    return sequence.split(CHAIN_SEPARATOR)


def replixdb_pdb_dir(root: str | Path, set_: str) -> Path:
    """Where :func:`download_replixdb_pdbs` extracts ``set_``'s PDBs under ``root``."""
    return Path(root) / PDB_DIR / set_


def replixdb_pdb_path(root: str | Path, set_: str, simulation_cfg: str, sequence: str) -> Path:
    """The PDB of ``sequence`` simulated with ``simulation_cfg`` in ``set_``, under ``root``."""
    return replixdb_pdb_dir(root, set_) / cfg_forcefield(simulation_cfg) / f"{sequence}.pdb"


def download_replixdb_pdbs(root: str | Path, sets: Sequence[str]) -> None:
    """Download and extract the PDB tar of every set in ``sets`` under ``root``, skipping the sets already there."""
    for set_ in sets:

        def fill(tmp: Path, set_: str = set_) -> None:
            from huggingface_hub import hf_hub_download

            tar_path = hf_hub_download(REPO_ID, f"{PDB_DIR}/pdbs_{set_}.tar", repo_type="dataset", local_dir=str(root))
            with tarfile.open(tar_path) as tar:
                tar.extractall(tmp, filter="data")

        fetch_dir(replixdb_pdb_dir(root, set_), fill)


def replixdb_pdb_paths(
    pdb_root: str | Path, shards: RaggedArrayShards, simulations: SimulationsMetadata
) -> list[list[Path]]:
    """Per sequence of ``simulations`` (in order), its PDB under every simulation configuration it was run with.

    Downloads the build's set of PDBs under ``pdb_root`` if needed.
    """
    set_ = shards.build_params["set"]
    download_replixdb_pdbs(pdb_root, [set_])
    cfgs: list[set[int]] = [set() for _ in simulations.sequences]
    for sid in (simulations.sim_to_seq >= 0).nonzero()[0].tolist():
        cfgs[simulations.sim_to_seq[sid]].add(int(simulations.sim_to_cfg[sid]))
    return [
        [replixdb_pdb_path(pdb_root, set_, SIMULATION_CFGS[c], sequence) for c in sorted(cfgs[i])]
        for i, sequence in enumerate(simulations.sequences)
    ]
