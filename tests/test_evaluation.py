"""Held-out data: ManyPeptidesMD's subsampled trajectories, and a split's systems as standardised reference data."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from md_dataloaders.reference import get_reference_data, reference_sequences
from md_dataloaders.simulation_cfgs import SIMULATION_CFGS
from md_dataloaders.sources.manypeptides import evaluation as mp_eval
from md_dataloaders.sources.manypeptides.evaluation import (
    TICA_MEAN_SHAPES,
    load_manypeptides_eval,
    manypeptides_eval_path,
)
from md_dataloaders.topology.read import read_topology
from md_dataloaders.transforms import system_from_pdb

PDB = Path(__file__).parent / "fixtures" / "pdbs" / "manypeptides" / "WCEPGLDW.pdb"  # a val peptide of the release


def write_eval(root, sequence, split, rng, features=None, frames=7, atoms=11):
    features = TICA_MEAN_SHAPES[split][sequence] if features is None else features
    arrays = {
        "sequence": np.array(sequence),
        "positions": rng.normal(size=(frames, atoms, 3)).astype(np.float32),
        "velocities": rng.normal(size=(frames, atoms, 3)).astype(np.float32),
        "tica_projection": rng.normal(size=(features, 4)),
        "tica_mean": rng.normal(size=features),
        "tica_dim": np.array(2),
    }
    path = manypeptides_eval_path(root, sequence, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return arrays


def test_manypeptides_eval_loads_release_layout(tmp_path):
    arrays = write_eval(tmp_path, "AL", "val", np.random.default_rng(0))
    path = manypeptides_eval_path(tmp_path, "AL", "val")
    assert path == tmp_path / "trajectories_subsampled/val/2AA/AL_subsampled.npz"
    ev = load_manypeptides_eval(tmp_path, "AL", "val")
    assert (ev.sequence, ev.split, ev.temperature, ev.tica_dim) == ("AL", "val", 310.0, 2)
    assert ev.positions.dtype == np.float32
    for k in ("positions", "tica_projection", "tica_mean"):
        np.testing.assert_array_equal(getattr(ev, k), arrays[k])


def test_manypeptides_eval_missing_or_stale(tmp_path):
    rng = np.random.default_rng(1)
    write_eval(tmp_path, "AL", "val", rng)
    with pytest.raises(FileNotFoundError, match="GQ"):
        load_manypeptides_eval(tmp_path, "GQ", "val")
    with pytest.raises(FileNotFoundError, match="test data for 'AL'"):  # a val peptide is not a test one
        load_manypeptides_eval(tmp_path, "AL", "test")
    with pytest.raises(ValueError, match="split"):
        load_manypeptides_eval(tmp_path, "AL", "train")
    write_eval(tmp_path, "EC", "val", rng, features=TICA_MEAN_SHAPES["val"]["EC"] - 1)
    with pytest.raises(ValueError, match="tica_mean"):
        load_manypeptides_eval(tmp_path, "EC", "val")


def test_manypeptides_eval_download_skips_existing(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []

    def snapshot_download(**kw):  # the release's layout, under the directory asked for
        calls.append(kw)
        target = Path(kw["local_dir"]) / "trajectories_subsampled" / "val" / "2AA"
        target.mkdir(parents=True)
        (target / "AL_subsampled.npz").write_bytes(b"")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    mp_eval.download_manypeptides_eval(tmp_path)
    assert [(c["repo_id"], c["allow_patterns"]) for c in calls] == [(mp_eval.REPO_ID, ["trajectories_subsampled/*"])]
    assert (tmp_path / "trajectories_subsampled" / "val" / "2AA" / "AL_subsampled.npz").is_file()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["trajectories_subsampled"]  # nothing partial left behind
    mp_eval.download_manypeptides_eval(tmp_path)
    assert len(calls) == 1


def test_reference_sequences_are_the_releases_and_a_subset_is_checked():
    val = reference_sequences("manypeptides", "val")
    assert (len(val), len(reference_sequences("manypeptides", "test")), val[0]) == (30, 90, "AL")
    assert reference_sequences("manypeptides", "val", ["WCEPGLDW", "AL"]) == ("WCEPGLDW", "AL")  # the subset's order
    assert reference_sequences("manypeptides", "val", []) == ()
    assert reference_sequences("replixdb", "val") == reference_sequences("replixdb", "test") == ()
    with pytest.raises(ValueError, match=r"\['AA'\] not among the 30 val sequences"):
        reference_sequences("manypeptides", "val", ["AL", "AA"])  # a test peptide
    with pytest.raises(ValueError, match="not among the 0 val"):
        reference_sequences("replixdb", "val", ["AK"])
    with pytest.raises(ValueError, match="the string"):
        reference_sequences("manypeptides", "val", "AL")
    with pytest.raises(ValueError, match="split"):
        reference_sequences("manypeptides", "train")
    with pytest.raises(ValueError, match="'oligo' is not one of"):
        reference_sequences("oligo", "val")


def test_reference_data_is_standardised_with_its_composed_system(tmp_path, monkeypatch):
    keys = ("n2c.n2c_residue-by-residue_standard",)
    atoms = read_topology(PDB).num_atoms
    arrays = write_eval(tmp_path, "WCEPGLDW", "val", np.random.default_rng(0), atoms=atoms)
    (tmp_path / "pdbs" / "val").mkdir(parents=True)
    shutil.copy(PDB, tmp_path / "pdbs" / "val")
    ref = get_reference_data("manypeptides", "val", "WCEPGLDW", normalization_std=0.5, return_permutations=keys,
                             root=tmp_path)  # fmt: skip
    assert (ref.source, ref.split, ref.sequence, ref.temperature, ref.normalization_std) == (
        "manypeptides", "val", "WCEPGLDW", 310.0, 0.5,
    )  # fmt: skip
    assert ref.x.dtype == np.float32
    assert np.abs(ref.x.mean(axis=1)).max() < 1e-6
    centred = arrays["positions"] - arrays["positions"].mean(axis=1, keepdims=True)
    np.testing.assert_allclose(ref.x * 0.5, centred, atol=1e-6)
    assert ref.pdb_path == tmp_path / "pdbs" / "val" / "WCEPGLDW.pdb"
    assert ref.tica.dim == 2
    np.testing.assert_array_equal(ref.tica.projection, arrays["tica_projection"])
    system = system_from_pdb(PDB, 310.0, keys)
    assert ref.system["atom"]["permutations"].keys() == system["atom"]["permutations"].keys()
    np.testing.assert_array_equal(
        ref.system["atom"]["encodings"]["atom_type"], system["atom"]["encodings"]["atom_type"]
    )
    attributes = ref.system["attributes"]
    assert (float(attributes["temperature"]), int(attributes["num_chains"]), float(attributes["com_r0_nm"])) == (
        310,
        1,
        0,
    )
    assert SIMULATION_CFGS[int(attributes["simulation_cfg_idx"])] == "manypeptides"
    none = get_reference_data("manypeptides", "val", "WCEPGLDW", normalization_std=0.5, return_permutations=False,
                              root=tmp_path)  # fmt: skip
    assert "permutations" not in none.system["atom"]

    monkeypatch.setenv("MD_DATALOADERS_ROOT", str(tmp_path / "md"))  # root defaults to the source's release
    (tmp_path / "md" / "releases").mkdir(parents=True)
    for name in ("pdbs", "trajectories_subsampled"):
        (tmp_path / name).rename(tmp_path / "md" / "releases" / name)
    (tmp_path / "md" / "releases").rename(tmp_path / "md" / "manypeptides")
    (tmp_path / "md" / "releases").mkdir()
    (tmp_path / "md" / "manypeptides").rename(tmp_path / "md" / "releases" / "manypeptides")
    default = get_reference_data("manypeptides", "val", "WCEPGLDW", normalization_std=0.5, return_permutations=keys)
    np.testing.assert_array_equal(default.x, ref.x)

    root = tmp_path / "md" / "releases" / "manypeptides"
    with pytest.raises(ValueError, match="not among the 30 val"):
        get_reference_data("manypeptides", "val", "AA", normalization_std=0.5, return_permutations=keys, root=root)
    with pytest.raises(ValueError, match="not among the 0 val"):
        get_reference_data("replixdb", "val", "AK", normalization_std=0.5, return_permutations=keys, root=root)
    with pytest.raises(TypeError, match="return_permutations"):
        get_reference_data("manypeptides", "val", "WCEPGLDW", normalization_std=0.5, root=root)
    write_eval(root, "WCEPGLDW", "val", np.random.default_rng(0), atoms=atoms - 1)
    with pytest.raises(ValueError, match=f"has {atoms} atoms, its trajectory {atoms - 1}"):
        get_reference_data(
            "manypeptides", "val", "WCEPGLDW", normalization_std=0.5, return_permutations=keys, root=root
        )


def test_manypeptides_pdbs_download_skips_splits_already_there(tmp_path, monkeypatch):
    import tarfile

    import huggingface_hub

    from md_dataloaders.sources.manypeptides.pdbs import REPO_ID, download_manypeptides_pdbs

    (tmp_path / "src" / "val").mkdir(parents=True)
    shutil.copy(PDB, tmp_path / "src" / "val")
    with tarfile.open(tmp_path / "val.tar", "w") as tar:
        tar.add(tmp_path / "src" / "val", arcname="val")
    calls = []

    def download(repo_id, filename, **kw):
        calls.append((repo_id, filename, kw["local_dir"]))
        return str(tmp_path / "val.tar")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    (tmp_path / "root" / "pdbs" / "train").mkdir(parents=True)
    download_manypeptides_pdbs(tmp_path / "root", ["train", "val"])
    assert calls == [(REPO_ID, "pdb_tarfiles/val.tar", str(tmp_path / "root"))]
    assert (tmp_path / "root" / "pdbs" / "val" / "WCEPGLDW.pdb").is_file()
    download_manypeptides_pdbs(tmp_path / "root", ["train", "val"])
    assert len(calls) == 1
