"""Energy tables per chain (a preprocessing-cache type) and per system, and the replix spec of a stream.

A chain's entry is replix's table-builder form (``rx.table_parts``: its own per-atom and per-term arrays, torsions
already grouped, and its force field's constants, ``shared``); a system's tables are its chains' joined in the order a
sample presents them (``rx.join_table_parts``, with the COM restraint at its simulation's radius) and laid out for the
stream's spec (``rx.make_atom_tables``, numpy).
replix and openmm are imported only where a System or tables are built.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from md_dataloaders.cache.store import CacheType, read_type, write_arrays
from md_dataloaders.cache.topology import BuildTopology, spawn_pool
from md_dataloaders.simulation_cfgs import COM_K, ENERGY_CFGS, SIMULATION_CFGS

if TYPE_CHECKING:
    import replix as rx


ENERGY_PREFIX = "energy_"
SIZES_PREFIX = "energy_sizes_"


def _replix() -> Any:
    """The replix module.

    Raises:
        ImportError: It is not installed (it comes with the ``energy`` extra).
    """
    try:
        import replix
    except ImportError as error:
        raise ImportError("energies need replix: pip install 'md-dataloaders[energy]'") from error
    return replix


def energy_type(simulation_cfg: str) -> CacheType:
    """The cache type of ``simulation_cfg``'s energy parameters (``energy_<cfg>``): replix's TableParts per chain.

    Stamped with the force field, its restraints and replix's TableParts format. Not computed from a Topology (it
    needs the PDBs' coordinates and replix): :func:`load_energy_params` fills it.

    Raises:
        ValueError: ``simulation_cfg`` is not a simulation configuration.
    """
    if simulation_cfg not in SIMULATION_CFGS:
        raise ValueError(f"{simulation_cfg!r} is not one of {SIMULATION_CFGS}")

    def stamp() -> str:
        rx = _replix()
        payload = json.dumps([ENERGY_CFGS[simulation_cfg], rx.TABLE_PARTS_VERSION])
        return hashlib.sha1(payload.encode(), usedforsecurity=False).hexdigest()[:16]

    return CacheType(ENERGY_PREFIX + simulation_cfg, 3, stamp)


def sizes_type(simulation_cfg: str) -> CacheType:
    """The cache type of the table sizes of a build's systems under ``simulation_cfg`` (``energy_sizes_<cfg>``).

    ``rx.system_sizes`` over the build's systems simulated with it, one ``size:<name>`` scalar each: what
    :func:`energy_spec` needs of them, so a stream does not join every system at every start. Stamped as
    :func:`energy_type`: :func:`load_energy_sizes` fills it.
    """
    return CacheType(SIZES_PREFIX + simulation_cfg, 1, energy_type(simulation_cfg).stamp)


def chain_energy_params(pdb_path: str | Path, chain: int | None, simulation_cfg: str) -> rx.SystemParams:
    """The replix parameters of one chain of a PDB alone, or of the whole system, under a simulation configuration.

    ``chain``: 0-based in file order; ``None``: every chain. The System has ``simulation_cfg``'s force field and
    restraints (:data:`ENERGY_CFGS`), no distance constraints and no COM restraint. The coordinates are read only by
    the chirality restraint's check of the native impropers. The parameters carry the topology's element masses, the
    weights of a COM restraint between chains.
    """
    rx = _replix()
    from openmm import app, unit

    pdb = app.PDBFile(str(pdb_path))
    chains = list(pdb.topology.chains())
    modeller = app.Modeller(pdb.topology, pdb.positions)
    if chain is not None:
        if not 0 <= chain < len(chains):
            raise ValueError(f"{pdb_path} has {len(chains)} chains, no chain {chain}")
        modeller.delete([c for i, c in enumerate(chains) if i != chain])
    forcefield, restraints = ENERGY_CFGS[simulation_cfg]
    system = rx.create_system(
        modeller.topology,
        np.asarray(modeller.getPositions().value_in_unit(unit.nanometer)),
        forcefield,
        constraints=None,
        chirality_restraint=restraints,
        omega_restraint=restraints,
    )
    return rx.SystemParams.from_openmm(system, modeller.topology)


def _chain_parts(args: tuple[Path, int, str]) -> rx.TableParts:
    rx = _replix()
    return rx.table_parts(chain_energy_params(*args))


def chains_to_arrays(chains: Sequence[rx.TableParts]) -> dict:
    """``rx.table_parts`` of several chains as the cache type's arrays, one row per chain.

    Per array of a chain's own, ``values:<name>`` (the chains' rows concatenated) and ``counts:<name>`` ``(C,)``;
    ``shared:<name>`` for the force field's constants, which every chain must agree on; ``element_masses``, the
    chains' element masses concatenated (one per atom, as ``values:masses``).

    Raises:
        ValueError: Chains disagree on a constant, have different arrays, carry a COM restraint, or lack element
            masses.
    """
    if any(c.com is not None for c in chains):
        raise ValueError("a chain alone has no COM restraint")
    if any(c.element_masses is None or len(c.element_masses) != c.n_atoms for c in chains):
        raise ValueError("a chain has no element masses: SystemParams.from_openmm(system, topology)")
    arrays = {}
    for name, value in chains[0].shared.items():
        if not all(np.array_equal(c.shared[name], value) for c in chains):
            raise ValueError(f"{name} is not one value shared by every chain")
        arrays[f"shared:{name}"] = np.asarray(value)
    for name in chains[0].own:
        if any(set(c.own) != set(chains[0].own) for c in chains):
            raise ValueError("chains have different arrays")
        rows = [np.asarray(c.own[name]) for c in chains]
        arrays[f"values:{name}"] = np.concatenate(rows)
        arrays[f"counts:{name}"] = np.array([len(r) for r in rows], np.int64)
    arrays["element_masses"] = np.concatenate([np.asarray(c.element_masses, float) for c in chains])
    return arrays


@dataclass(frozen=True, eq=False)
class EnergyParams:
    """One simulation configuration's tables of a build's chains, from :func:`load_energy_params`.

    Rows are the cache's ``chains``: each chain's own arrays and element masses, and the force field's ``shared``
    constants.
    """

    simulation_cfg: str
    shared: dict[str, np.ndarray] = field(repr=False)
    values: dict[str, np.ndarray] = field(repr=False)
    counts: dict[str, np.ndarray] = field(repr=False)  # (C,) per name of ``values``
    offsets: dict[str, np.ndarray] = field(repr=False)  # (C + 1,)
    element_masses: np.ndarray = field(repr=False)  # per atom, as ``values["masses"]``

    @classmethod
    def from_arrays(cls, simulation_cfg: str, arrays: Mapping[str, np.ndarray]) -> EnergyParams:
        """From :func:`chains_to_arrays`'s arrays."""
        names = [k.removeprefix("values:") for k in arrays if k.startswith("values:")]
        counts = {k: np.asarray(arrays[f"counts:{k}"]) for k in names}
        return cls(
            simulation_cfg,
            {k.removeprefix("shared:"): v for k, v in arrays.items() if k.startswith("shared:")},
            {k: arrays[f"values:{k}"] for k in names},
            counts,
            {k: np.concatenate([[0], np.cumsum(c)]) for k, c in counts.items()},
            np.asarray(arrays["element_masses"]),
        )

    @property
    def num_atoms(self) -> np.ndarray:
        """``(C,)`` each chain's atom count."""
        return self.counts["masses"]

    def part(self, chain: int) -> rx.TableParts:
        """Chain ``chain``'s ``rx.TableParts`` (its own atom indices, no COM restraint)."""
        rx = _replix()
        own = {k: v[self.offsets[k][chain] : self.offsets[k][chain + 1]] for k, v in self.values.items()}
        atoms = slice(self.offsets["masses"][chain], self.offsets["masses"][chain + 1])
        return rx.TableParts(self.shared, own, element_masses=self.element_masses[atoms])


def system_parts(params: EnergyParams, chains: Sequence[int], com_r0_nm: float) -> rx.TableParts:
    """The ``rx.TableParts`` of ``chains`` (rows of ``params``) joined in that order.

    The COM restraint is at ``com_r0_nm`` (:data:`COM_K`; NaN: none).
    """
    rx = _replix()
    return rx.join_table_parts([params.part(c) for c in chains], com_r0_nm=float(com_r0_nm), com_k=COM_K)


def system_tables(spec: rx.BatchSpec, params: EnergyParams, chains: Sequence[int], com_r0_nm: float) -> dict:
    """The replix per-atom tables (one system, numpy, no leading axis) for ``spec`` of ``chains`` joined in order.

    ``rx.make_atom_tables`` of :func:`system_parts`, its one row.
    """
    rx = _replix()
    import jax

    return jax.tree.map(lambda a: a[0], rx.make_atom_tables(spec, [system_parts(params, chains, com_r0_nm)]))


def pdb_table_parts(pdb_path: str | Path, simulation_cfg: str) -> rx.TableParts:
    """The ``rx.TableParts`` of the system in a PDB (no COM restraint), for ``rx.make_spec`` / ``make_atom_tables``."""
    rx = _replix()
    return rx.table_parts(chain_energy_params(pdb_path, None, simulation_cfg))


def energy_spec(
    energy_params: Sequence[Mapping[int, EnergyParams]],
    topologies: Sequence[BuildTopology],
    systems: Sequence[Sequence[tuple[int, int]]],
    sizes: Sequence[Mapping[int, Mapping[str, int]]],
    n_atoms: int,
    dtype: str = "float64",
    pair_mode: str = "dense",
) -> rx.BatchSpec:
    """One replix spec for every system of a stream, so that any sample's tables fit it.

    ``n_atoms`` atoms (the padding's), every other size the most any system has, with the COM restraint.
    ``systems[k]``: build ``k``'s (sequence index, configuration index) pairs; ``sizes[k]``: its systems' table sizes
    by configuration index (:func:`load_energy_sizes`); ``dtype``, ``pair_mode``: replix's.

    Raises:
        ValueError: A system has more than ``n_atoms`` atoms, or the configurations' potentials differ in form
            (replix compiles them differently: ff14SB/OBC1 with a GBNeck2 force field), so their systems cannot
            share a batch.
    """
    rx = _replix()
    first: dict[int, rx.TableParts] = {}  # one system per configuration: its force field's constants
    for by_cfg, topology, pairs in zip(energy_params, topologies, systems, strict=True):
        for seq, cfg in pairs:
            if cfg not in first:
                first[cfg] = system_parts(by_cfg[cfg], topology.chain_rows(seq), np.nan)
    all_sizes = [by_cfg[cfg] for by_cfg in sizes for cfg in by_cfg]
    largest = {name: max(s[name] for s in all_sizes) for name in all_sizes[0]}
    if largest["n_atoms"] > n_atoms:
        raise ValueError(f"a system has {largest['n_atoms']} atoms, more than the padding's {n_atoms}")
    largest["n_atoms"] = n_atoms
    specs = {
        cfg: rx.make_spec([p], dtype, pair_mode, atom_multiple=1, sizes=largest, com=True) for cfg, p in first.items()
    }
    if len(set(specs.values())) > 1:
        names = [SIMULATION_CFGS[c] for c in specs]
        raise ValueError(f"simulation configurations {names} have potentials of different forms: no one batch")
    return next(iter(specs.values()))


def load_energy_sizes(
    cache_dir: str | Path, topology: BuildTopology, params: EnergyParams, sequences: Sequence[int]
) -> dict[str, int]:
    """The table sizes of the build's systems ``sequences`` (indices) under ``params``' configuration.

    From the build's preprocessing cache ``cache_dir``; a missing or stale file is filled first, by joining every
    system once (``rx.system_sizes``).
    """
    cache_dir, type_ = Path(cache_dir), sizes_type(params.simulation_cfg)
    arrays = read_type(cache_dir, type_, topology.build_id, topology.chains)
    if arrays is None:
        rx = _replix()
        parts = [system_parts(params, topology.chain_rows(seq), np.nan) for seq in sequences]
        computed = {f"size:{name}": np.int64(value) for name, value in rx.system_sizes(parts).items()}
        write_arrays(cache_dir, type_, topology.build_id, topology.chains, computed)
        arrays = read_type(cache_dir, type_, topology.build_id, topology.chains)
    return {name.removeprefix("size:"): int(value) for name, value in arrays.items()}


def load_energy_params(
    cache_dir: str | Path,
    build_id: str,
    chains: Sequence[str],
    simulation_cfg: str,
    chain_pdbs: Callable[[], Mapping[str, tuple[Path, int]]],
    workers: int = 0,
) -> EnergyParams:
    """``simulation_cfg``'s tables of the build's ``chains`` from its preprocessing cache ``cache_dir``.

    A missing or stale file is filled first: ``chain_pdbs()`` names each chain's PDB and its index there, and
    ``workers`` processes (0: this one) build the chains' Systems.
    """
    cache_dir, type_ = Path(cache_dir), energy_type(simulation_cfg)
    arrays = read_type(cache_dir, type_, build_id, chains)
    if arrays is None:
        pdbs = chain_pdbs()
        jobs = [(*pdbs[c], simulation_cfg) for c in chains]
        if workers <= 0:
            computed = [_chain_parts(job) for job in jobs]
        else:
            with spawn_pool(workers) as pool:
                computed = list(pool.map(_chain_parts, jobs, chunksize=16))
        write_arrays(cache_dir, type_, build_id, chains, chains_to_arrays(computed))
        arrays = read_type(cache_dir, type_, build_id, chains)
    return EnergyParams.from_arrays(simulation_cfg, arrays)
