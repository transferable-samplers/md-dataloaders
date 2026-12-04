"""What a source is: the record every other module reads instead of naming a source.

A :class:`Source` says how to open one of its builds, how a system's name splits into chains, and where the PDBs of a
build's systems are. A source with held-out systems also gives a :class:`HeldOut`. The sources are registered in
:data:`md_dataloaders.sources.SOURCES`.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from md_dataloaders.format.ragged_array import RaggedArrayShards

if TYPE_CHECKING:
    from md_dataloaders.sources.simulations import SimulationsMetadata


@dataclass(frozen=True)
class Tica:
    """A TICA model fitted on a system's full trajectory.

    ``projection`` ``(features, components)`` and ``mean`` ``(features,)`` float64, with ``dim`` the number of
    components to keep.
    """

    projection: np.ndarray = field(compare=False, repr=False)
    mean: np.ndarray = field(compare=False, repr=False)
    dim: int


@dataclass(frozen=True)
class HeldOutSystem:
    """One held-out system as its source stores it.

    ``positions`` ``(frames, atoms, 3)`` float32 nm at ``temperature`` K, the PDB whose atoms are in that order, and
    its TICA model if the source has one.
    """

    positions: np.ndarray = field(compare=False, repr=False)
    temperature: float
    pdb_path: Path
    tica: Tica | None = None


@dataclass(frozen=True)
class HeldOut:
    """A source's held-out data.

    ``sequences``: split (``"val"`` / ``"test"``) -> its systems, in the release's order. ``simulation_cfg``: the
    configuration they were simulated with. ``load(root, split, sequence)``: one system from the release under
    ``root``, downloading what is missing.
    """

    sequences: Mapping[str, tuple[str, ...]]
    simulation_cfg: str
    load: Callable[[Path, str, str], HeldOutSystem]


@dataclass(frozen=True)
class AttributeRanges:
    """The extent of a source's per-sample attributes (``batch["attributes"]``) over all its sets, as released: for a
    model to check its own embedding bounds against. Declared, not checked by the build.

    ``temperature_k``: ``(min, max)`` K. ``frame_max``: the largest ``frame``. ``com_r0_max_nm``: the largest dimer
    restraint radius (0 for a monomer). ``max_chains``: the most chains in a system.
    """

    temperature_k: tuple[float, float]
    frame_max: int
    com_r0_max_nm: float
    max_chains: int


@dataclass(frozen=True)
class SetSizes:
    """The largest frame of a source's set, for padding: ``max_atoms`` and ``max_residues`` (amino acids over all
    chains)."""

    max_atoms: int
    max_residues: int


@dataclass(frozen=True)
class Source:
    """One source of builds.

    ``load_dataset(root, name)``: the build named ``name`` under ``root``. ``chain_names(sequence)``: the names of the
    chains of the system named ``sequence``, in its PDB's chain order. ``pdb_paths(pdb_root, shards, simulations)``:
    per sequence of ``simulations`` (in order), the system's PDBs under the release at ``pdb_root`` (one per simulation
    configuration it was run with; downloaded if missing). ``held_out``: its held-out data, if any.
    ``attribute_ranges``: the extent of its attributes, if set. ``set_sizes``: per set (a build's ``set``), its largest
    frame, for the sets measured.
    """

    name: str
    load_dataset: Callable[[str | Path, str], RaggedArrayShards]
    chain_names: Callable[[str], list[str]]
    pdb_paths: Callable[[Path, RaggedArrayShards, "SimulationsMetadata"], list[list[Path]]]
    held_out: HeldOut | None = None
    attribute_ranges: AttributeRanges | None = None
    set_sizes: Mapping[str, SetSizes] = field(default_factory=dict)
