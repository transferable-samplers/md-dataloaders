"""The sources of builds, and what is done the same way for every one of them.

:data:`SOURCES` is the one place a source is registered (a :class:`.source.Source` per name). Adding a source is a
subpackage that provides its record (and the script that packs its release into a build), and an entry here.
:func:`load_topology` and :func:`chain_pdbs` read a build's systems through its source's record.
"""

from collections.abc import Sequence
from pathlib import Path

from md_dataloaders.cache.store import CACHE_DIR
from md_dataloaders.cache.topology import TYPES, BuildTopology, load_build_topology, read_chain_topologies
from md_dataloaders.format.ragged_array import RaggedArrayShards
from md_dataloaders.sources.manypeptides import load_manypeptides_dataset
from md_dataloaders.sources.manypeptides import pdbs as manypeptides_pdbs
from md_dataloaders.sources.manypeptides.evaluation import HELD_OUT as MANYPEPTIDES_HELD_OUT
from md_dataloaders.sources.replixdb import ATTRIBUTE_RANGES as REPLIXDB_ATTRIBUTE_RANGES
from md_dataloaders.sources.replixdb import SET_SIZES as REPLIXDB_SET_SIZES
from md_dataloaders.sources.replixdb import load_replixdb_dataset
from md_dataloaders.sources.replixdb import pdbs as replixdb_pdbs
from md_dataloaders.sources.simulations import SimulationsMetadata
from md_dataloaders.sources.source import AttributeRanges, HeldOut, HeldOutSystem, SetSizes, Source, Tica

__all__ = [
    "SOURCES", "AttributeRanges", "HeldOut", "HeldOutSystem", "SetSizes", "Source", "Tica", "chain_pdbs", "get_source",
    "load_topology",
]  # fmt: skip

SOURCES: dict[str, Source] = {
    source.name: source
    for source in (
        Source(
            "manypeptides",
            load_manypeptides_dataset,
            manypeptides_pdbs.chain_names,
            manypeptides_pdbs.manypeptides_pdb_paths,
            MANYPEPTIDES_HELD_OUT,
        ),
        Source(
            "replixdb",
            load_replixdb_dataset,
            replixdb_pdbs.chain_names,
            replixdb_pdbs.replixdb_pdb_paths,
            attribute_ranges=REPLIXDB_ATTRIBUTE_RANGES,
            set_sizes=REPLIXDB_SET_SIZES,
        ),
    )
}


def get_source(name: str) -> Source:
    """The source registered as ``name``.

    Raises:
        ValueError: There is none.
    """
    if name not in SOURCES:
        raise ValueError(f"source {name!r} is not one of {tuple(SOURCES)}")
    return SOURCES[name]


def load_topology(
    source: Source,
    shards: RaggedArrayShards,
    simulations: SimulationsMetadata,
    pdb_root: str | Path,
    types: Sequence[str] = TYPES,
    cache_dir: str | Path | None = None,
    workers: int = 0,
) -> BuildTopology:
    """The topology of the build ``shards`` of ``source`` with ``types`` loaded from its preprocessing cache.

    The cache is ``<build>/preprocessing_cache`` unless ``cache_dir``; a requested type that is missing or stale is
    filled from the PDBs under ``pdb_root``, read by ``workers`` processes (0: this one).

    Raises:
        ValueError: A chain differs between two systems, or a system between two simulation configurations.
    """
    cache_dir = Path(shards.paths[0]).parent / CACHE_DIR if cache_dir is None else Path(cache_dir)
    names = [source.chain_names(sequence) for sequence in simulations.sequences]

    def chain_topologies() -> dict:
        paths = source.pdb_paths(Path(pdb_root), shards, simulations)
        return read_chain_topologies(simulations.sequences, names, paths, workers)

    return load_build_topology(cache_dir, shards.build_id, simulations.sequences, names, chain_topologies, types)


def chain_pdbs(
    source: Source, shards: RaggedArrayShards, simulations: SimulationsMetadata, pdb_root: str | Path
) -> dict[str, tuple[Path, int]]:
    """Every chain's PDB and its chain index there, by name, for the build ``shards`` of ``source``.

    A chain's PDB is the first system holding it, under the first of its simulation configurations (every PDB of a
    chain has the same atoms).
    """
    out: dict[str, tuple[Path, int]] = {}
    paths = source.pdb_paths(Path(pdb_root), shards, simulations)
    for sequence, system_paths in zip(simulations.sequences, paths, strict=True):
        for index, name in enumerate(source.chain_names(sequence)):
            out.setdefault(name, (system_paths[0], index))
    return out
