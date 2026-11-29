"""Held-out reference data: one val / test system of a source, as the training chain would present it.

:func:`reference_sequences` is a split's systems (the package owns the lists; a caller may ask for a subset) and
:func:`get_reference_data` is one of them: every frame centred and divided by the standardisation std, with the
system's encodings and permutations as :func:`md_dataloaders.transforms.build_transform`'s chain composes them. No
random transform, no padding: a held-out system is evaluated alone.

A source's held-out data is its :class:`md_dataloaders.sources.HeldOut`. ManyPeptidesMD has both splits; ReplixDB has
no held-out data yet, so its splits are empty.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from md_dataloaders.energy.params import pdb_table_parts
from md_dataloaders.paths import release_root
from md_dataloaders.simulation_cfgs import simulation_cfg_idx
from md_dataloaders.sources import Tica, get_source
from md_dataloaders.topology.read import read_topology
from md_dataloaders.transforms.chain import compose_system

if TYPE_CHECKING:
    import replix as rx

SPLITS = ("val", "test")


@dataclass(frozen=True)
class ReferenceData:
    """One held-out system (from :func:`get_reference_data`).

    ``x`` is ``(frames, atoms, 3)`` float32: every frame centred and divided by ``normalization_std`` (nm), so
    ``x * normalization_std`` is nm. ``system`` is ``{"atom": {"encodings", "permutations"}, "residue": {...},
    "attributes": {...}}``, unpadded, with the attributes of a training sample (``temperature``, ``simulation_cfg_idx``,
    ``com_r0_nm``, ``num_chains``). ``pdb_path`` is the system's PDB (its atoms in ``x``'s order).
    ``table_parts``: with ``return_table_parts``, the system's replix ``TableParts``
    (:mod:`md_dataloaders.energy`)::

        spec = rx.make_spec([reference.table_parts], "float64", atom_multiple=1)
        tables = rx.pair_tables(spec, rx.make_atom_tables(spec, [reference.table_parts]))
        energy, forces = rx.make_energy_and_force_fn(spec)(tables, x * reference.normalization_std)
    """

    source: str
    split: str
    sequence: str
    x: np.ndarray = field(compare=False, repr=False)
    normalization_std: float
    temperature: float
    system: dict[str, Any] = field(compare=False, repr=False)
    pdb_path: Path
    tica: Tica | None
    table_parts: rx.TableParts | None = field(default=None, compare=False, repr=False)


def reference_sequences(source: str, split: str, subset: Sequence[str] | None = None) -> tuple[str, ...]:
    """The held-out systems of ``split`` (``"val"`` or ``"test"``) of ``source``: all, or ``subset`` in its order.

    Raises:
        ValueError: ``source`` or ``split`` is unknown, or ``subset`` names a system the split does not hold.
    """
    held_out = get_source(source).held_out
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    sequences = () if held_out is None else tuple(held_out.sequences.get(split, ()))
    if subset is None:
        return sequences
    if isinstance(subset, str):
        raise ValueError(f"subset must be a sequence of names, got the string {subset!r}")
    if unknown := [s for s in subset if s not in sequences]:
        raise ValueError(f"{unknown} not among the {len(sequences)} {split} sequences of {source}")
    return tuple(subset)


def get_reference_data(
    source: str,
    split: str,
    sequence: str,
    *,
    normalization_std: float,
    return_permutations: bool | Sequence[str],
    return_table_parts: bool = False,
    root: str | Path | None = None,
) -> ReferenceData:
    """Held-out ``sequence`` of ``split`` of ``source``, standardised, with its composed system.

    Args:
        source: ``"manypeptides"`` (``"replixdb"`` has no held-out data).
        split: ``"val"`` or ``"test"``.
        sequence: One of :func:`reference_sequences` of that split.
        normalization_std: Standardisation std (nm), the training chain's.
        return_permutations: :func:`md_dataloaders.transforms.build_transform`'s (required): the atom permutations
            named, every one (``True``), or none (``False``).
        return_table_parts: Also the system's replix ``TableParts`` (:mod:`md_dataloaders.energy`), built from its
            PDB under its source's simulation configuration.
        root: The source's release (its trajectories and PDBs, downloaded when missing); default
            :func:`md_dataloaders.paths.release_root` of the source.

    Raises:
        ValueError: ``sequence`` is not in the split, its file is a stale download, or its PDB and trajectory
            disagree on the atom count.
        RuntimeError: ``root`` is left to its default and :func:`md_dataloaders.paths.data_root` has none.
    """
    reference_sequences(source, split, [sequence])
    held_out = get_source(source).held_out  # not None: the split holds the sequence
    root = release_root(source) if root is None else Path(root)
    system = held_out.load(root, split, sequence)
    topology = read_topology(system.pdb_path)
    positions = system.positions
    if positions.shape[1] != topology.num_atoms:
        raise ValueError(
            f"{sequence}: {system.pdb_path} has {topology.num_atoms} atoms, its trajectory {positions.shape[1]}"
        )
    x = (positions - positions.mean(axis=1, keepdims=True)) / np.float32(normalization_std)
    composed = compose_system(topology, system.temperature, return_permutations)
    if int(composed["attributes"]["num_chains"]) != 1:  # held-out data records no centre-of-mass restraint
        raise NotImplementedError(f"{sequence}: a held-out system of several chains")
    composed["attributes"] |= {
        "simulation_cfg_idx": np.int16(simulation_cfg_idx(held_out.simulation_cfg)),
        "com_r0_nm": np.float32(0.0),
    }
    return ReferenceData(
        source,
        split,
        sequence,
        x.astype(np.float32, copy=False),
        float(normalization_std),
        system.temperature,
        composed,
        system.pdb_path,
        system.tica,
        pdb_table_parts(system.pdb_path, held_out.simulation_cfg) if return_table_parts else None,
    )
