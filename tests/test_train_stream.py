"""make_train_stream: a config of builds from two sources becomes one mixed, resumable stream of padded batches."""

import itertools
import shutil
from pathlib import Path

import numpy as np
import pytest

from md_dataloaders import train_stream
from md_dataloaders.simulation_cfgs import SIMULATION_CFGS
from md_dataloaders.sources.manypeptides import DATASET_NAME
from md_dataloaders.sources.replixdb import FORCEFIELDS
from md_dataloaders.testing import write_ragged_array_dir
from md_dataloaders.topology.read import read_topology
from md_dataloaders.train_stream import make_train_stream
from md_dataloaders.transforms import compose_system, system_from_pdb

FIXTURES = Path(__file__).parent / "fixtures" / "pdbs"
MP_PDBS, RX_PDBS = sorted((FIXTURES / "manypeptides").glob("*.pdb")), sorted((FIXTURES / "replixdb").glob("*.pdb"))
MP_ATOMS = {f"H-{p.stem}-OH": read_topology(p).num_atoms for p in MP_PDBS}
RX_ATOMS = {p.stem: read_topology(p).num_atoms for p in RX_PDBS}
REPLIXDB = "replixdb-remd-small-burn0p1-tilt4-frames"
RX_CFGS = tuple(c for c in SIMULATION_CFGS if c.startswith("replixdb-"))  # a ReplixDB build holds only its own
KEYS = ("n2c.n2c_residue-by-residue_standard",)
TRANSFORM = {
    "return_permutations": KEYS,
    "normalization_std": 0.5,
    "padding": {"max_atoms": 160, "max_residues": 16},
    "roto_translation": {"box_constraint": 3.0, "translation": "box"},
}


@pytest.fixture
def datasets(tmp_path):
    """A toy ManyPeptidesMD build and a toy ReplixDB build of the fixture systems, each with its release's PDBs."""
    write_ragged_array_dir(
        tmp_path / "builds" / DATASET_NAME,
        7,
        6,
        build_params={"seed": 42},
        sequences=list(MP_ATOMS),
        atom_counts=MP_ATOMS,
    )
    write_ragged_array_dir(
        tmp_path / "builds" / REPLIXDB,
        10,
        6,
        seed=1,
        sequences=list(RX_ATOMS),
        atom_counts=RX_ATOMS,
        cfgs=RX_CFGS,
        build_params={"set": "small", "burn_in": 0.1, "tilt": 4.0, "seed": 42, "forcefield": None},
    )
    (tmp_path / "mp" / "pdbs" / "train").mkdir(parents=True)
    for pdb in MP_PDBS:
        shutil.copy(pdb, tmp_path / "mp" / "pdbs" / "train")
    for ff in FORCEFIELDS:  # the toy build cycles its simulations through every ReplixDB configuration
        (tmp_path / "rx" / "pdbs" / "small" / ff).mkdir(parents=True)
        for pdb in RX_PDBS:
            shutil.copy(pdb, tmp_path / "rx" / "pdbs" / "small" / ff)
    root = tmp_path / "builds"
    return {
        DATASET_NAME: {"source": "manypeptides", "root": root, "pdb_root": tmp_path / "mp", "batch_size": 4,
                       "num_streams": 2},
        REPLIXDB: {"source": "replixdb", "root": root, "pdb_root": tmp_path / "rx", "batch_size": 8, "num_streams": 4},
    }  # fmt: skip


def test_two_sources_mix_at_their_quotas_and_resume(datasets):
    stream = make_train_stream(datasets, TRANSFORM, seed=3)
    assert (stream.batch_size, stream.host_count, stream.num_streams) == (12, 1, 6)
    assert stream.fingerprints["mix_num_sources"] == "2"
    assert "augmentation" in stream.fingerprints
    assert [t.sequences for t in stream.topologies] == [tuple(MP_ATOMS), tuple(RX_ATOMS)]
    full = list(itertools.islice(stream.batches(), 5))
    assert full[0]["x"].shape == (12, 160, 3)
    assert all(np.bincount(b["source_idx"], minlength=2).tolist() == [4, 8] for b in full)
    resumed = list(itertools.islice(make_train_stream(datasets, TRANSFORM, seed=3).batches(2), 3))
    assert all(np.array_equal(a["x"], b["x"]) for a, b in zip(full[2:], resumed, strict=True))
    other = make_train_stream(datasets, {**TRANSFORM, "roto_translation": {"box_constraint": 3.0}}, seed=3)
    assert other.fingerprints["augmentation"] != stream.fingerprints["augmentation"]


def test_a_source_alone_gives_its_share_of_the_mix(datasets):
    mixed = next(make_train_stream(datasets, TRANSFORM).batches())
    alone = next(make_train_stream({REPLIXDB: datasets[REPLIXDB]}, TRANSFORM).batches())
    rows = {x.tobytes() for x in alone["x"]}
    assert sum(x.tobytes() in rows for x in mixed["x"][mixed["source_idx"] == 1]) == 0  # keyed by its source_idx
    first = make_train_stream({REPLIXDB: datasets[REPLIXDB], DATASET_NAME: datasets[DATASET_NAME]}, TRANSFORM)
    batch = next(first.batches())
    assert sum(x.tobytes() in rows for x in batch["x"][batch["source_idx"] == 0]) == 8


def test_box_fallbacks_are_flagged_and_warned_about_rarely(datasets, caplog, monkeypatch):
    """A frame that fits no rotation stays in its batch, flagged; the warning is not repeated every step."""
    monkeypatch.setattr(train_stream, "BOX_WARNING_EVERY", 3)
    tight = {**TRANSFORM, "roto_translation": {"box_constraint": 0.5, "translation": "box"}}
    stream = make_train_stream({REPLIXDB: datasets[REPLIXDB]}, tight)
    with caplog.at_level("WARNING", logger="md_dataloaders.train_stream"):
        batches = list(itertools.islice(stream.batches(), 7))
    assert all(batch["attributes"]["box_fallback"].any() and batch["x"].shape[0] == 8 for batch in batches)
    messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(messages) == 3  # steps 0, 3 and 6, not all seven
    first = batches[0]
    names = {stream.topologies[0].sequences[i] for i in first["seq_idx"][first["attributes"]["box_fallback"]].tolist()}
    assert messages[0].startswith(
        f"{int(first['attributes']['box_fallback'].sum())} frames in steps 0 to 0 fit no rotation"
    )
    assert messages[0].endswith(", ".join(sorted(names)[:5]))
    assert "batch['attributes']['box_fallback']" in messages[0]
    assert messages[1].startswith(
        f"{sum(int(b['attributes']['box_fallback'].sum()) for b in batches[1:4])} frames in steps 1 to 3"
    )


def test_a_bad_config_is_refused_before_any_build_is_read(datasets, tmp_path):
    nowhere = {name: {**d, "root": tmp_path / "nowhere"} for name, d in datasets.items()}
    with pytest.raises(ValueError, match="at least one dataset"):
        make_train_stream({}, TRANSFORM)
    with pytest.raises(ValueError, match="must give .* and at most"):
        make_train_stream({REPLIXDB: {"batch_size": 8, "num_streams": 4}}, TRANSFORM)
    with pytest.raises(ValueError, match="must give .* and at most"):
        make_train_stream({REPLIXDB: {**nowhere[REPLIXDB], "glob": "*"}}, TRANSFORM)
    with pytest.raises(ValueError, match="'oligo' of .* is not one of"):
        make_train_stream({REPLIXDB: {**nowhere[REPLIXDB], "source": "oligo"}}, TRANSFORM)
    with pytest.raises(ValueError, match="must divide over 3 hosts"):
        make_train_stream(nowhere, TRANSFORM, host_count=3)
    with pytest.raises(ValueError, match="translation"):
        make_train_stream(nowhere, {**TRANSFORM, "roto_translation": {"translation": "sideways"}})
    # every transform setting, too: nothing below needs a build to be refused
    with pytest.raises(ValueError, match=r"unknown transform settings \['return_permutation'\]"):
        make_train_stream(nowhere, {**TRANSFORM, "return_permutation": KEYS})
    with pytest.raises(ValueError, match=r"the transform needs \['return_permutations'\]"):
        make_train_stream(nowhere, {k: v for k, v in TRANSFORM.items() if k != "return_permutations"})
    with pytest.raises(ValueError, match="not an atom permutation key"):
        make_train_stream(nowhere, {**TRANSFORM, "return_permutations": ["n2c_standard"]})
    with pytest.raises(ValueError, match="padding must give exactly"):
        make_train_stream(nowhere, {**TRANSFORM, "padding": {"max_atoms": 160}})
    with pytest.raises(ValueError, match=r"unknown energy_tables settings \['precision'\]"):
        make_train_stream(nowhere, {**TRANSFORM, "energy_tables": {"precision": "float64"}})
    with pytest.raises(FileNotFoundError, match="no dataset"):
        make_train_stream(nowhere, TRANSFORM)
    with pytest.raises(ValueError, match="not a ManyPeptidesMD dataset name"):
        make_train_stream({REPLIXDB: {**datasets[REPLIXDB], "source": "manypeptides"}}, TRANSFORM)
    with pytest.raises(ValueError, match="exceed max_atoms=100"):
        make_train_stream(datasets, {**TRANSFORM, "padding": {"max_atoms": 100, "max_residues": 16}})


def test_a_system_that_does_not_fit_is_refused_before_the_energy_cache_is_filled(datasets, monkeypatch):
    def no_energy(*args, **kwargs):
        raise AssertionError("the energy cache was reached")

    monkeypatch.setattr(train_stream, "load_build_energy", no_energy)
    small = {**TRANSFORM, "padding": {"max_atoms": 100, "max_residues": 16}, "energy_tables": {}}
    with pytest.raises(ValueError, match="exceed max_atoms=100"):
        make_train_stream(datasets, small)


def test_system_from_pdb_is_compose_system_of_its_topology():
    pdb = RX_PDBS[0]
    a, b = system_from_pdb(pdb, 300.0, KEYS), compose_system(read_topology(pdb), 300.0, KEYS)
    for level in ("atom", "residue"):
        for kind in ("encodings", "permutations"):
            assert a[level][kind].keys() == b[level][kind].keys()
            assert all(np.array_equal(a[level][kind][k], b[level][kind][k]) for k in a[level][kind])


def test_paths_default_to_the_package_root(datasets, tmp_path, monkeypatch):
    """Without ``root`` / ``pdb_root``: ``<root>/builds/<name>`` and ``<root>/releases/<source>``."""
    explicit = next(make_train_stream(datasets, TRANSFORM).batches())
    (tmp_path / "md" / "releases").mkdir(parents=True)
    (tmp_path / "builds").rename(tmp_path / "md" / "builds")
    (tmp_path / "mp").rename(tmp_path / "md" / "releases" / "manypeptides")
    (tmp_path / "rx").rename(tmp_path / "md" / "releases" / "replixdb")
    shutil.rmtree(tmp_path / "md" / "builds" / REPLIXDB / "preprocessing_cache")  # refilled from the default pdb_root
    bare = {name: {k: v for k, v in d.items() if k not in ("root", "pdb_root")} for name, d in datasets.items()}
    monkeypatch.setenv("MD_DATALOADERS_ROOT", str(tmp_path / "md"))
    assert np.array_equal(next(make_train_stream(bare, TRANSFORM).batches())["x"], explicit["x"])
    monkeypatch.delenv("MD_DATALOADERS_ROOT")
    monkeypatch.setenv("SCRATCH", str(tmp_path / "scratch"))
    (tmp_path / "scratch").mkdir()
    (tmp_path / "md").rename(tmp_path / "scratch" / "md-dataloaders")
    assert np.array_equal(next(make_train_stream(bare, TRANSFORM).batches())["x"], explicit["x"])
    monkeypatch.delenv("SCRATCH")
    with pytest.raises(RuntimeError, match="MD_DATALOADERS_ROOT"):
        make_train_stream(bare, TRANSFORM)
