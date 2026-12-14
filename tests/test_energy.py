"""md_dataloaders.energy: a batch's replix tables and a held-out system's parameters give OpenMM's (Reference) energies,
through replix's own functions."""

import shutil
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
rx = pytest.importorskip("replix")
jax.config.update("jax_enable_x64", True)

from md_dataloaders.cache.store import CACHE_DIR  # noqa: E402
from md_dataloaders.energy.params import energy_type, load_energy_params, pdb_table_parts  # noqa: E402
from md_dataloaders.reference import ReferenceData  # noqa: E402
from md_dataloaders.simulation_cfgs import COM_K, ENERGY_CFGS, SIMULATION_CFGS  # noqa: E402
from md_dataloaders.sources.manypeptides import DATASET_NAME  # noqa: E402
from md_dataloaders.testing import write_ragged_array_dir  # noqa: E402
from md_dataloaders.topology.read import read_topology  # noqa: E402
from md_dataloaders.train_stream import make_train_stream, simulated_systems  # noqa: E402
from md_dataloaders.transforms.compose import CHAIN_SWAP  # noqa: E402
from md_dataloaders.transforms.static import EnergyTables  # noqa: E402
from md_dataloaders.sources.replixdb import FORCEFIELDS  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "pdbs"
MP_PDBS, RX_PDBS = sorted((FIXTURES / "manypeptides").glob("*.pdb")), sorted((FIXTURES / "replixdb").glob("*.pdb"))
REPLIXDB = "replixdb-remd-small-burn0p1-tilt4-frames"
REPLIXDB_CFGS = ("replixdb-ff14sbonlysc-short", "replixdb-gb99dms-short")
STD = 0.5
TRANSFORM = {
    "return_permutations": False,
    "normalization_std": STD,
    "padding": {"max_atoms": 160, "max_residues": 16},
    "energy_tables": {"dtype": "float64"},
}


def make_stream(tmp_path, builds=("replixdb",), **transform):
    """A mix of toy builds of the fixture systems: ``"manypeptides"`` (its configuration) and ``"replixdb"`` (both
    of ReplixDB's, the same systems under each)."""
    root, datasets = tmp_path / "builds", {}
    if "manypeptides" in builds:
        atoms = {f"H-{p.stem}-OH": read_topology(p).num_atoms for p in MP_PDBS}
        write_ragged_array_dir(
            root / DATASET_NAME, len(atoms), 6, seed=0, sequences=list(atoms), atom_counts=atoms,
            com_r0_dimers_only=True, cfgs=("manypeptides",),
        )  # fmt: skip
        (tmp_path / "mp" / "pdbs" / "train").mkdir(parents=True)
        for pdb in MP_PDBS:
            shutil.copy(pdb, tmp_path / "mp" / "pdbs" / "train")
        datasets[DATASET_NAME] = {
            "source": "manypeptides", "root": root, "pdb_root": tmp_path / "mp", "batch_size": 4, "num_streams": 2,
        }  # fmt: skip
    if "replixdb" in builds:
        atoms = {p.stem: read_topology(p).num_atoms for p in RX_PDBS}
        write_ragged_array_dir(
            root / REPLIXDB, 2 * len(atoms), 6, seed=1, sequences=list(atoms), atom_counts=atoms,
            build_params={"set": "small", "burn_in": 0.1, "tilt": 4.0, "seed": 42, "forcefield": None},
            com_r0_dimers_only=True, cfgs=REPLIXDB_CFGS,
        )  # fmt: skip
        for ff in FORCEFIELDS:
            (tmp_path / "rx" / "pdbs" / "small" / ff).mkdir(parents=True)
            for pdb in RX_PDBS:
                shutil.copy(pdb, tmp_path / "rx" / "pdbs" / "small" / ff)
        datasets[REPLIXDB] = {
            "source": "replixdb", "root": root, "pdb_root": tmp_path / "rx", "batch_size": 8, "num_streams": 4,
        }  # fmt: skip
    return make_train_stream(datasets, {**TRANSFORM, **transform}, seed=3)


@pytest.fixture
def stream(tmp_path):
    return make_stream(tmp_path)


def pdb_of(stream, source_idx, seq_idx):
    sequence = stream.topologies[source_idx].sequences[seq_idx]
    if SIMULATION_CFGS[next(iter(stream.energy_params[source_idx]))] == "manypeptides":
        return FIXTURES / "manypeptides" / f"{sequence.removeprefix('H-').removesuffix('-OH')}.pdb"
    return FIXTURES / "replixdb" / f"{sequence}.pdb"


def openmm_energy_forces(pdb_path, cfg, com_r0_nm):
    """OpenMM (Reference) energy and forces of the whole system at its PDB coordinates, built by replix's own
    builder as the simulations were (no distance constraints)."""
    import openmm
    from openmm import unit

    forcefield, restraints = ENERGY_CFGS[cfg]
    dimer = bool(np.isfinite(com_r0_nm))
    system, _, x = rx.build_system(
        pdb_path, forcefield, constraints=None, chirality_restraint=restraints, omega_restraint=restraints,
        com_restraint=dimer, com_r0_nm=float(com_r0_nm) if dimer else None, com_k=COM_K,
    )  # fmt: skip
    context = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    context.setPositions(x * unit.nanometer)
    state = context.getState(getEnergy=True, getForces=True)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    return energy, state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer), x


def chain_order(stream, source_idx, seq_idx, swap):
    """The system's atoms (build order indices) in the order a sample with ``swap`` presents them."""
    topology = stream.topologies[source_idx]
    rows = topology.chain_rows(seq_idx)
    sizes = [int(topology.atom_offsets[r + 1] - topology.atom_offsets[r]) for r in rows]
    blocks = np.split(np.arange(sum(sizes)), np.cumsum(sizes)[:-1])
    return np.concatenate(blocks[::-1] if swap else blocks)


@pytest.mark.parametrize("builds", [("replixdb",), ("manypeptides",)])
def test_a_batch_at_pdb_coordinates_has_openmms_energies_and_forces(tmp_path, builds):
    stream = make_stream(tmp_path, builds)
    if builds == ("replixdb",):  # a batch with both force fields and a dimer with its COM restraint
        batch = next(
            b for b in stream.batches()
            if len(set(b["attributes"]["simulation_cfg_idx"].tolist())) == 2 and b["attributes"]["com_r0_nm"].any()
        )  # fmt: skip
    else:
        batch = next(iter(stream.batches()))
    size, n = batch["x"].shape[:2]
    assert stream.energy_spec.n_atoms == n
    expected_e, expected_f, x = np.zeros(size), np.zeros((size, n, 3)), np.zeros((size, n, 3))
    for i in range(size):
        k, s, c = (
            int(batch["source_idx"][i]),
            int(batch["seq_idx"][i]),
            int(batch["attributes"]["simulation_cfg_idx"][i]),
        )
        com_r0_nm = float(batch["attributes"]["com_r0_nm"][i]) or np.nan
        e, f, pos = openmm_energy_forces(pdb_of(stream, k, s), SIMULATION_CFGS[c], com_r0_nm)
        expected_e[i], expected_f[i, : len(pos)] = e, f
        x[i, : len(pos)] = (pos - pos.mean(0) + 0.3) / STD  # any rigid move leaves the energy unchanged
    mask = jax.numpy.asarray(batch["atom"]["mask"])
    spec = stream.energy_spec
    energy_and_force = rx.make_energy_and_force_fn(spec)  # the caller's whole interface
    e, f = energy_and_force(rx.pair_tables(spec, batch["energy_tables"]), x * stream.normalization_std)  # pads at 0
    assert np.allclose(e, expected_e, rtol=1e-8, atol=1e-6)
    assert np.allclose(f, expected_f, rtol=1e-7, atol=1e-5 * np.abs(expected_f).max())
    assert not np.any(np.asarray(f)[~np.asarray(mask)])


def test_manypeptides_and_replixdb_potentials_do_not_share_a_stream(tmp_path):
    with pytest.raises(ValueError, match="different forms"):
        make_stream(tmp_path, ("manypeptides", "replixdb"))
    assert make_stream(tmp_path / "b", ("manypeptides", "replixdb"), energy_tables=None).energy_spec is None


def test_a_dimer_presented_in_either_chain_order_carries_that_orders_tables(stream):
    k = 0
    topology = stream.topologies[k]
    s, cfg = next((s, c) for s, c in simulated_systems(stream.mix.sources[k]) if "_" in topology.sequences[s])
    step = EnergyTables(stream.topologies, stream.energy_params, stream.energy_spec)
    energy_and_force = rx.make_energy_and_force_fn(stream.energy_spec)
    e0, f0, pos = openmm_energy_forces(pdb_of(stream, k, s), SIMULATION_CFGS[cfg], 3.0)
    for swap in (False, True):
        attributes = {"simulation_cfg_idx": cfg, "com_r0_nm": 3.0}
        sample = {"source_idx": k, "seq_idx": s, "attributes": attributes, CHAIN_SWAP: swap}
        tables = jax.tree.map(lambda a: a[None], step(sample, None)["energy_tables"])
        tables = rx.pair_tables(stream.energy_spec, tables)
        order = chain_order(stream, k, s, swap)
        e, f = energy_and_force(tables, rx.pad_positions([pos[order]], stream.energy_spec.n_atoms))
        assert np.isclose(float(e[0]), e0, rtol=1e-10)
        assert np.allclose(np.asarray(f[0, : len(order)]), f0[order], atol=1e-8 * np.abs(f0).max())


def test_the_parameters_are_a_cache_type_read_back_without_the_pdbs(stream):
    k = 0
    topology, spec = stream.topologies[k], stream.mix.sources[k]
    cache_dir = Path(spec.shards.paths[0]).parent / CACHE_DIR
    assert (cache_dir / f"{energy_type('replixdb-gb99dms-short').name}.npz").is_file()

    def no_pdbs():
        raise AssertionError("the cache should be read, not refilled")

    params = load_energy_params(cache_dir, topology.build_id, topology.chains, "replixdb-gb99dms-short", no_pdbs)
    assert len(params.num_atoms) == len(topology.chains)


def test_the_table_sizes_are_cached_so_a_restart_joins_one_system_per_configuration(tmp_path, monkeypatch):
    """The spec from the cached sizes is the spec from joining every system, and a second start does not join them."""
    from md_dataloaders.energy import params as energy

    first = make_stream(tmp_path)
    build, topology = first.mix.sources[0], first.topologies[0]
    cache_dir = Path(build.shards.paths[0]).parent / CACHE_DIR
    assert all((cache_dir / f"{energy.sizes_type(cfg).name}.npz").is_file() for cfg in REPLIXDB_CFGS)
    parts = [
        energy.system_parts(first.energy_params[0][cfg], topology.chain_rows(seq), np.nan)
        for seq, cfg in simulated_systems(build)
    ]
    sizes = {**rx.system_sizes(parts), "n_atoms": 160}
    full = rx.make_spec(parts[:1], "float64", "dense", atom_multiple=1, sizes=sizes, com=True)
    assert first.energy_spec == full

    joined = []
    system_parts = energy.system_parts
    monkeypatch.setattr(energy, "system_parts", lambda *a, **k: (joined.append(1), system_parts(*a, **k))[1])
    datasets = {
        REPLIXDB: {
            "source": "replixdb",
            "root": tmp_path / "builds",
            "pdb_root": tmp_path / "rx",
            "batch_size": 8,
            "num_streams": 4,
        }
    }
    again = make_train_stream(datasets, TRANSFORM, seed=3)
    assert again.energy_spec == full
    assert len(joined) == len(REPLIXDB_CFGS) < len(parts)  # one per configuration, for its force field's constants


def test_without_energy_tables_the_chain_and_batches_are_unchanged(tmp_path):
    with_energy = make_stream(tmp_path / "a")
    without = make_stream(tmp_path / "b", energy_tables=None)
    assert without.energy_params is None
    assert without.energy_spec is None
    assert "energy_tables" not in next(iter(without.batches()))
    names = [type(t).__name__ for t in with_energy.transform.transforms]
    assert [type(t).__name__ for t in without.transform.transforms] == [n for n in names if n != "EnergyTables"]


def test_a_held_out_system_has_openmms_energies_and_forces():
    import openmm
    from openmm import app, unit

    pdb_path = MP_PDBS[1]
    pdb = app.PDBFile(str(pdb_path))
    system = app.ForceField("amber14-all.xml", "implicit/obc1.xml").createSystem(
        pdb.topology, nonbondedMethod=app.CutoffNonPeriodic, nonbondedCutoff=2.0 * unit.nanometer, constraints=None
    )  # transferable_samplers' make_openmm_system, built without replix
    pos = pdb.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    frames = pos[None] + 0.01 * np.random.default_rng(0).normal(size=(5, *pos.shape))
    context = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    expected_e, expected_f = [], []
    for frame in frames:
        context.setPositions(frame * unit.nanometer)
        state = context.getState(getEnergy=True, getForces=True)
        expected_e.append(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        expected_f.append(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
    x = (frames - frames.mean(1, keepdims=True)) / STD  # float64: float32 rounding alone moves these 1e-6 relative
    params = pdb_table_parts(pdb_path, "manypeptides")
    reference = ReferenceData("manypeptides", "val", pdb_path.stem, x, STD, 310.0, {}, pdb_path, None, params)
    spec = rx.make_spec([reference.table_parts], "float64", atom_multiple=1)  # the caller's whole interface
    tables = rx.pair_tables(spec, rx.make_atom_tables(spec, [reference.table_parts]))
    e, f = rx.make_energy_and_force_fn(spec)(tables, x * reference.normalization_std)
    assert np.allclose(e, expected_e, rtol=1e-8)
    assert np.allclose(np.asarray(f)[:, : pos.shape[0]], expected_f, atol=1e-6 * np.abs(expected_f).max())
