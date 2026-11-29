"""From a mix config to the host's training batches, in one call.

:func:`make_train_stream` takes what a config file can hold (the builds to mix, by name, each with its source, its
roots, its quota of every batch and its stream count; the transform chain's settings) and does the rest: it opens
every build, reads its ``simulations.json``, loads (or fills) its preprocessing cache, builds the mix
(:mod:`md_dataloaders.streams.mixed_step_stream`) and the transform chain
(:func:`md_dataloaders.transforms.build_transform`). Builds of different sources mix as builds of one do. It never
downloads or builds trajectories: a build that is not there is an error (its PDBs are fetched to fill the cache).

Batch ``g`` is a pure function of the config and ``g``, augmentations included, for any ``num_workers`` dividing
every build's ``num_streams``: a resume is ``batches(start_step=g)``.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from md_dataloaders.cache.store import CACHE_DIR
from md_dataloaders.cache.topology import BuildTopology
from md_dataloaders.paths import builds_root, release_root
from md_dataloaders.simulation_cfgs import SIMULATION_CFGS
from md_dataloaders.sources import SOURCES, Source, chain_pdbs, load_topology
from md_dataloaders.sources.simulations import load_simulations
from md_dataloaders.streams.mixed_step_stream import MixedStepSpec, mixed_step_fingerprint
from md_dataloaders.streams.step_stream import StepSpec
from md_dataloaders.transforms.chain import build_transform, check_transform_settings
from md_dataloaders.transforms.compose import Compose
from md_dataloaders.transforms.pad import stack_batch

if TYPE_CHECKING:
    import replix as rx

    from md_dataloaders.energy.params import EnergyParams

DATASET_KEYS = ("source", "batch_size", "num_streams")
PATH_KEYS = ("root", "pdb_root")  # optional: md_dataloaders.paths gives the defaults
ENERGY_KEYS = ("dtype", "pair_mode")  # of the transform's ``energy_tables``
UNITS = "nm"  # the chain's: the standardisation std and the atom noise are in nm
BOX_WARNING_EVERY = 1000  # steps between two warnings about frames that fit no rotation into the box

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainStream:
    """The host's training batches of a mix (from :func:`make_train_stream`).

    ``topologies[k]`` is build ``k``'s (``k`` a sample's ``source_idx``; its ``sequences`` are what ``seq_idx``
    indexes). A batch is :class:`md_dataloaders.transforms.Pad`'s padded batch plus, per sample, ``source_idx``,
    ``seq_idx``, ``attributes`` (:class:`md_dataloaders.sources.simulations.SimulationsMetadata`'s, with a box
    ``box_fallback``: True on a frame that fit no rotation into the box, still in the batch for the caller to mask)
    and, with ``energy_tables``,
    ``energy_tables``: replix per-atom tables (numpy) of the batch's systems for ``energy_spec``, row ``i`` sample
    ``i`` (``energy_params[k]``: build ``k``'s per-chain parameters by configuration index). Their energies and
    forces::

        spec = stream.energy_spec
        energy_and_force = rx.make_energy_and_force_fn(spec)
        energy, forces = energy_and_force(rx.pair_tables(spec, batch["energy_tables"]), x * stream.normalization_std)

    ``x`` standardised, as ``batch["x"]`` (its padding atoms are moved out of the way by replix); kJ/mol and kJ/mol/nm,
    zero on padding atoms.
    """

    mix: MixedStepSpec
    transform: Compose
    topologies: tuple[BuildTopology, ...]
    num_workers: int
    per_worker_buffer_size: int
    normalization_std: float
    energy_params: tuple[dict[int, EnergyParams], ...] | None = None
    energy_spec: rx.BatchSpec | None = None

    @property
    def batch_size(self) -> int:
        """Samples per batch over all hosts."""
        return self.mix.batch_size * self.host_count

    @property
    def host_count(self) -> int:
        """Hosts sharing the builds."""
        return self.mix.sources[0].host_count

    @property
    def num_streams(self) -> int:
        """Streams per host, all builds together."""
        return sum(spec.num_streams for spec in self.mix.sources)

    @property
    def fingerprints(self) -> dict[str, str]:
        """What the batches depend on (the mix and the transform chain), to compare on resume."""
        return {**mixed_step_fingerprint(self.mix), "augmentation": self.transform.fingerprint()}

    def batches(self, start_step: int = 0) -> Iterator[dict[str, Any]]:
        """Batches ``start_step, start_step + 1, ...`` of this host, transformed in ``num_workers`` Grain processes.

        Frames that fit no rotation into the box stay in their batch, flagged in
        ``batch["attributes"]["box_fallback"]``; a warning names some of their sequences when the first one appears
        and then at most every
        :data:`BOX_WARNING_EVERY` steps.
        """
        from md_dataloaders.streams.step_grain import mixed_step_grain_dataset  # Grain only where batches are drawn

        it = iter(
            mixed_step_grain_dataset(
                self.mix, self.transform, stack_batch, start_step, self.num_workers, self.per_worker_buffer_size
            )
        )
        frames, names, since, next_warning = 0, set(), start_step, start_step
        try:
            for step, batch in enumerate(it, start_step):
                fallback = batch["attributes"].get("box_fallback")
                if fallback is not None and fallback.any():
                    frames += int(fallback.sum())
                    names |= self._sequences(batch, fallback)
                if frames and step >= next_warning:
                    logger.warning(
                        f"{frames} frames in steps {since} to {step} fit no rotation into the box (box_constraint); "
                        f"they are flagged in batch['attributes']['box_fallback']: {', '.join(sorted(names)[:5])}"
                    )
                    frames, names, since, next_warning = 0, set(), step + 1, step + BOX_WARNING_EVERY
                yield batch
        finally:
            it.close()

    def _sequences(self, batch: Mapping[str, Any], rows: Any) -> set[str]:
        """The sequences of the batch's samples ``rows`` (a mask)."""
        pairs = zip(batch["source_idx"][rows].tolist(), batch["seq_idx"][rows].tolist(), strict=True)
        return {self.topologies[k].sequences[i] for k, i in pairs}


def simulated_systems(spec: StepSpec) -> list[tuple[int, int]]:
    """The (sequence index, configuration index) pairs of a build's simulations, sorted."""
    sims = spec.enrich
    held = sims.sim_to_seq >= 0
    return sorted(set(zip(sims.sim_to_seq[held].tolist(), sims.sim_to_cfg[held].tolist(), strict=True)))


def load_build_energy(
    spec: StepSpec, topology: BuildTopology, source: Source, pdb_root: Path, workers: int = 0
) -> tuple[dict[int, EnergyParams], dict[int, dict[str, int]]]:
    """A build's energy parameters, and its systems' table sizes, by index of the simulation configurations it holds.

    From its preprocessing cache (``<build>/preprocessing_cache``), filled from ``pdb_root`` if missing.
    """
    from md_dataloaders.energy.params import load_energy_params, load_energy_sizes

    cache_dir = Path(spec.shards.paths[0]).parent / CACHE_DIR
    pdbs = functools.partial(chain_pdbs, source, spec.shards, spec.enrich, pdb_root)
    params, sizes = {}, {}
    for cfg in sorted({cfg for _, cfg in simulated_systems(spec)}):
        params[cfg] = load_energy_params(
            cache_dir, topology.build_id, topology.chains, SIMULATION_CFGS[cfg], pdbs, workers
        )
        sequences = [seq for seq, c in simulated_systems(spec) if c == cfg]
        sizes[cfg] = load_energy_sizes(cache_dir, topology, params[cfg], sequences)
    return params, sizes


def make_train_stream(
    datasets: Mapping[str, Mapping[str, Any]],
    transform: Mapping[str, Any],
    *,
    seed: int = 0,
    host_index: int = 0,
    host_count: int = 1,
    num_workers: int = 0,
    per_worker_buffer_size: int = 2,
    topology_workers: int = 0,
) -> TrainStream:
    """The training stream of the mix of ``datasets`` through the transform chain.

    Args:
        datasets: The builds to mix, in order (a build's position is its ``source_idx``), by dataset name (the
            build's directory name). Each gives ``source`` (a key of :data:`SOURCES`), ``batch_size`` (its samples
            in every batch over all hosts) and ``num_streams`` (its shards mixed per host batch; must divide its
            per-host batch size), and may give ``root`` (the directory holding the build's; default
            :func:`md_dataloaders.paths.builds_root`) and ``pdb_root`` (the source's release, read only to fill the
            preprocessing cache; default :func:`md_dataloaders.paths.release_root` of the source).
        transform: :func:`md_dataloaders.transforms.build_transform`'s keyword arguments (required:
            ``normalization_std``, ``padding``, ``return_permutations``; optional: ``return_encodings``,
            ``shuffle_chains``, ``roto_translation``, ``atom_noise_max_nm``) and ``energy_tables`` (default none;
            needs the ``energy`` extra): replix's ``dtype``
            (default ``"float64"``) and ``pair_mode`` (default ``"dense"``); every sample then carries its system's
            replix tables (:mod:`md_dataloaders.energy`), from each build's preprocessing
            cache, filled from its release's PDBs if missing.
        seed: Seeds the shard layouts, the in-shard orders and the per-sample generators.
        host_index: This host (``jax.process_index()``).
        host_count: Hosts sharing the builds (``jax.process_count()``).
        num_workers: Grain processes (0: this one); must divide every build's ``num_streams``; does not change the
            batches.
        per_worker_buffer_size: Batches each Grain worker prefetches.
        topology_workers: Processes reading PDBs (building Systems, for energy parameters) when a preprocessing
            cache is filled (0: this one).

    Raises:
        ValueError: A dataset entry is malformed or its source unknown, a batch size does not divide over the hosts,
            a transform setting is unknown, missing or inconsistent (all checked before any build is read), a build's
            positions are not in nm, a name does not match its build,
            a system does not fit the padding, or (with ``energy_tables``) the mix's simulation configurations have
            potentials of different forms (ManyPeptidesMD's ff14SB/OBC1 with ReplixDB's GBNeck2).
        FileNotFoundError: No build of that name under its root.
        RuntimeError: A path is left to its default and :func:`md_dataloaders.paths.data_root` has none.
    """
    if not datasets:
        raise ValueError("a mix needs at least one dataset")
    for name, d in datasets.items():  # everything a config can get wrong, before any I/O
        if not set(DATASET_KEYS) <= set(d) <= {*DATASET_KEYS, *PATH_KEYS}:
            raise ValueError(f"dataset {name} must give {DATASET_KEYS} and at most {PATH_KEYS}, got {tuple(d)}")
        if d["source"] not in SOURCES:
            raise ValueError(f"source {d['source']!r} of {name} is not one of {tuple(SOURCES)}")
        if d["batch_size"] % host_count:
            raise ValueError(f"batch size {d['batch_size']} of {name} must divide over {host_count} hosts")
    transform = dict(transform)
    energy_tables = transform.pop("energy_tables", None)
    energy_tables = None if energy_tables is None else dict(energy_tables)
    if energy_tables is not None and (unknown := [key for key in energy_tables if key not in ENERGY_KEYS]):
        raise ValueError(f"unknown energy_tables settings {unknown}: there are {ENERGY_KEYS}")
    check_transform_settings(transform)
    max_atoms, max_residues = int(transform["padding"]["max_atoms"]), int(transform["padding"]["max_residues"])

    specs = []
    for source_id, (name, d) in enumerate(datasets.items()):
        root = d.get("root")
        shards = SOURCES[d["source"]].load_dataset(builds_root() if root is None else root, name)
        if shards.units != UNITS:
            raise ValueError(f"the positions of {name} are in {shards.units}, the transform chain takes {UNITS}")
        specs.append(
            StepSpec(
                shards,
                int(d["batch_size"]) // host_count,
                int(d["num_streams"]),
                seed,
                source_id=source_id,
                host_index=host_index,
                host_count=host_count,
                enrich=load_simulations(shards),
            )
        )
    mix = MixedStepSpec(tuple(specs))
    topologies, pdb_roots = [], []
    for build, d in zip(mix.sources, datasets.values(), strict=True):  # the slow part, once the mix is known good
        pdb_root = d.get("pdb_root")
        pdb_root = release_root(d["source"]) if pdb_root is None else Path(pdb_root)
        pdb_roots.append(pdb_root)
        topology = load_topology(SOURCES[d["source"]], build.shards, build.enrich, pdb_root, workers=topology_workers)
        topology.check_fits(max_atoms, max_residues)
        topologies.append(topology)
    energy_params = energy_spec = None
    if energy_tables is not None:  # the slow part again, from the same PDBs, once the topologies are known good
        from md_dataloaders.energy.params import energy_spec as make_energy_spec

        loaded = [
            load_build_energy(build, topology, SOURCES[d["source"]], pdb_root, topology_workers)
            for build, topology, d, pdb_root in zip(mix.sources, topologies, datasets.values(), pdb_roots, strict=True)
        ]
        energy_params = tuple(params for params, _ in loaded)
        systems = [simulated_systems(build) for build in mix.sources]
        sizes = [build_sizes for _, build_sizes in loaded]
        energy_spec = make_energy_spec(energy_params, topologies, systems, sizes, max_atoms, **energy_tables)
    return TrainStream(
        mix,
        build_transform(topologies, **transform, energy_params=energy_params, energy_spec=energy_spec),
        tuple(topologies),
        num_workers,
        per_worker_buffer_size,
        float(transform["normalization_std"]),
        energy_params,
        energy_spec,
    )
