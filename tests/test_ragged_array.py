"""Ragged-array shards: the decoder, self-describing shard loading, build names and simulations.json."""

import json
import shutil

import numpy as np
import pytest

from md_dataloaders.format.ragged_array import (
    load_ragged_array_shards,
    load_shard,
    make_sample_decoder,
    ragged_array_fingerprints,
)
from md_dataloaders.simulation_cfgs import SIMULATION_CFGS
from md_dataloaders.sources.replixdb import dataset_name, load_replixdb_dataset, num_residues, parse_dataset_name
from md_dataloaders.sources.simulations import load_simulations
from md_dataloaders.testing import RELEASE_VERSIONS, cfg_of, com_r0_of, write_ragged_array_dir

NUM_SHARDS, K = 8, 7


@pytest.fixture
def ragged_dir(tmp_path):
    write_ragged_array_dir(tmp_path / "ragged", NUM_SHARDS, K)
    return tmp_path / "ragged"


def _first_sample(shards):
    return make_sample_decoder(shards.fields)(shards.load(0), 0)


def test_decoder_fields_and_shapes(ragged_dir):
    shards = load_ragged_array_shards(ragged_dir)
    arrays = load_shard(shards.paths[0])
    decode = make_sample_decoder(("frame", "temperature"))
    for i in range(K):
        s = decode(arrays, i)
        assert set(s) == {"x", "frame", "temperature"}
        assert all(isinstance(v, np.ndarray) for v in s.values())
        assert s["x"].dtype == np.float32
        assert s["x"].shape[1] == 3
        assert 2 <= s["x"].shape[0] < 6
        # as stored
        assert s["frame"].dtype == np.int32
        assert s["frame"].shape == ()
        assert s["temperature"].dtype == np.float32
        assert np.all(s["x"] == i)
        assert int(s["frame"]) == i
        assert float(s["temperature"]) == 300 + i
    with pytest.raises(ValueError, match="do not exist"):
        shards.check_fields(("sequence",))
    with pytest.raises(ValueError, match="no fields"):
        load_shard(shards.paths[0], ("sequence",))


def test_fields_read_from_the_shards(ragged_dir, tmp_path):
    """The fields are whatever the build wrote, in its order, with its dtypes; a shard with others is refused."""
    shards = load_ragged_array_shards(ragged_dir)
    assert shards.fields == ("simulation_id", "replica", "frame", "temperature")
    sample = _first_sample(shards)
    assert {k: sample[k].dtype for k in shards.fields} == {
        "simulation_id": np.int32,
        "replica": np.int16,
        "frame": np.int32,
        "temperature": np.float32,
    }
    with np.load(ragged_dir / "00002.npz") as z:
        arrays = {k: z[k] for k in z.files}
    np.savez(ragged_dir / "00002.npz", **arrays, forces=np.zeros_like(arrays["positions"][:K]))
    with pytest.raises(RuntimeError, match="holds fields"):
        shards.load(2)
    shards.load(1)  # the others still load


def test_load_from_bare_npz_files(ragged_dir, tmp_path):
    """The .npz files alone are enough: copied elsewhere, they load with the same identity and fingerprints.
    (``simulations.json`` is the build's metadata: the format does not read it.)"""
    (ragged_dir / "simulations.json").unlink()
    shards = load_ragged_array_shards(ragged_dir)
    assert len(shards.paths) == NUM_SHARDS
    assert shards.samples_per_shard == K
    with pytest.raises(FileNotFoundError, match="finalize"):
        load_simulations(shards)
    assert sorted(f.name for f in ragged_dir.iterdir()) == [f"{b:05d}.npz" for b in range(NUM_SHARDS)]
    copy = tmp_path / "elsewhere"
    shutil.copytree(ragged_dir, copy)
    assert ragged_array_fingerprints(load_ragged_array_shards(copy)) == ragged_array_fingerprints(shards)
    assert np.array_equal(_first_sample(load_ragged_array_shards(copy))["x"], _first_sample(shards)["x"])


def test_load_rejects_missing_or_extra_shards(ragged_dir, tmp_path):
    (ragged_dir / "00003.npz").unlink()
    with pytest.raises(FileNotFoundError, match="1 of 8 shards"):
        load_ragged_array_shards(ragged_dir)
    write_ragged_array_dir(tmp_path / "bigger", NUM_SHARDS + 2, K, seed=1)
    for b in (3, 8, 9):  # a bigger build's files copied over this one
        shutil.copy(tmp_path / "bigger" / f"{b:05d}.npz", ragged_dir)
    with pytest.raises(ValueError, match="beyond"):
        load_ragged_array_shards(ragged_dir)
    (ragged_dir / "00000.npz").unlink()
    with pytest.raises(FileNotFoundError, match="00000.npz"):
        load_ragged_array_shards(ragged_dir)


def test_load_rejects_shards_without_identity(ragged_dir):
    with np.load(ragged_dir / "00000.npz") as z:
        old = {k: z[k] for k in z.files if k != "build_params"}
    np.savez(ragged_dir / "00000.npz", **old)
    with pytest.raises(ValueError, match="rebuild"):
        load_ragged_array_shards(ragged_dir)


def test_build_params_exposed_and_expected(ragged_dir, tmp_path):
    shards = load_ragged_array_shards(ragged_dir, expect={"set": "small", "burn_in": 0.1, "tilt": 1})
    assert shards.build_params["tilt"] == 1.0
    with pytest.raises(ValueError, match="tilt"):
        load_ragged_array_shards(ragged_dir, expect={"tilt": 4})
    with pytest.raises(ValueError, match="absent"):
        load_ragged_array_shards(ragged_dir, expect={"temperature_cut": 400})
    # same build_id, but a shard whose build_params differ is refused when the stream loads it
    write_ragged_array_dir(tmp_path / "tilted", NUM_SHARDS, K, build_params={"set": "small", "tilt": 4.0})
    shutil.copy(tmp_path / "tilted" / "00002.npz", ragged_dir)
    with pytest.raises(RuntimeError, match="params"):
        shards.verify(2, load_shard(shards.paths[2]))


@pytest.mark.parametrize(
    "case",
    [
        ("other build, same shape", dict(seed=1)),
        ("other size", dict(k=K + 1)),
        ("renamed", None),
    ],
)
def test_foreign_shard_fails_when_loaded(ragged_dir, case):
    """A shard that does not belong at its position fails when it is loaded, rather than streaming."""
    name, other = case
    shards = load_ragged_array_shards(ragged_dir)
    target = 3
    if other is None:  # swap two shards' files
        a, b = ragged_dir / f"{target:05d}.npz", ragged_dir / f"{(target + 1) % NUM_SHARDS:05d}.npz"
        tmp = a.with_suffix(".swap")
        a.rename(tmp), b.rename(a), tmp.rename(b)
    else:
        write_ragged_array_dir(ragged_dir.parent / "other", NUM_SHARDS, other.get("k", K), seed=other.get("seed", 0))
        shutil.copy(ragged_dir.parent / "other" / f"{target:05d}.npz", ragged_dir)
    with pytest.raises(RuntimeError, match="different builds"):
        shards.load(target)


def test_simulations_json(ragged_dir):
    """simulations.json: per simulation its sequence, simulation configuration and COM radius (None for a monomer),
    added to a sample by simulation_id; one from another build, with an incomplete entry, a simulation named twice or
    an unknown configuration is refused."""
    shards = load_ragged_array_shards(ragged_dir)
    meta = load_simulations(shards)
    assert meta.record == {"release_versions": RELEASE_VERSIONS}
    radii = [None if np.isnan(r) else float(r) for r in meta.com_r0]
    assert radii == [com_r0_of(b) for b in range(NUM_SHARDS)]
    assert [SIMULATION_CFGS[c] for c in meta.sim_to_cfg] == [cfg_of(b) for b in range(NUM_SHARDS)]
    with pytest.raises(KeyError):
        meta.seq_index(NUM_SHARDS)
    sample = meta({"simulation_id": np.int32(3), "temperature": np.float32(303), "frame": np.int32(7)})
    assert sample["sequence"] == meta.sequences[sample["seq_idx"]]
    attributes = sample["attributes"]
    assert {k: v.dtype for k, v in attributes.items()} == {
        "temperature": np.float32,
        "frame": np.int32,
        "simulation_cfg_idx": np.int16,
        "com_r0_nm": np.float32,
        "num_chains": np.int32,
    }
    assert (float(attributes["temperature"]), float(attributes["com_r0_nm"])) == (303.0, np.float32(com_r0_of(3)))
    assert int(attributes["num_chains"]) == len(sample["sequence"].split("_"))
    assert int(attributes["frame"]) == 7
    monomer = meta({"simulation_id": np.int32(2), "temperature": np.float32(302), "frame": np.int32(0)})["attributes"]
    assert float(monomer["com_r0_nm"]) == 0.0  # no restraint
    path = ragged_dir / "simulations.json"
    good = json.loads(path.read_text())
    for bad, match in [
        ({**good, "build_id": "another-build"}, "another-build"),
        ({**good, "simulations": [{"simulation_id": 0, "sequence": "AK"}]}, "has no"),
        ({**good, "simulations": good["simulations"][:1] * 2}, "twice"),
    ]:
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=match):
            load_simulations(shards)
    path.write_text(json.dumps({**good, "simulations": [{**good["simulations"][0], "simulation_cfg": "tip3p"}]}))
    with pytest.raises(KeyError, match="tip3p"):
        load_simulations(shards)


def test_fingerprints(ragged_dir, tmp_path):
    base = ragged_array_fingerprints(load_ragged_array_shards(ragged_dir))
    assert base == {
        "ragged_array_build": "test-8-7-0",
        "ragged_array_num_shards": "8",
        "ragged_array_samples_per_shard": "7",
    }
    write_ragged_array_dir(tmp_path / "rebuilt", NUM_SHARDS, K, seed=0, build_id="another-build")
    assert (
        ragged_array_fingerprints(load_ragged_array_shards(tmp_path / "rebuilt"))["ragged_array_build"]
        == "another-build"
    )


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("replixdb-remd-small-burn0p1-tilt8-frames", {"set": "small", "burn_in": 0.1, "tilt": 8.0}),
        ("replixdb-remd-large-burn0-tilt1-frames", {"set": "large", "burn_in": 0.0, "tilt": 1.0}),
        ("replixdb-remd-medium-burn0p25-tilt2p5-frames", {"set": "medium", "burn_in": 0.25, "tilt": 2.5}),
        ("replixdb-remd-small-burn0-tiltinf-frames", {"set": "small", "burn_in": 0.0, "tilt": float("inf")}),
        ("replixdb-remd-small-burn1e-05-tilt1e+06-frames", {"set": "small", "burn_in": 1e-5, "tilt": 1e6}),
        (
            "replixdb-remd-small-burn0p1-tilt8-max2res-frames",
            {"set": "small", "burn_in": 0.1, "tilt": 8.0, "max_residues": 2},
        ),
        (
            "replixdb-remd-small-burn1e-05-tilt8-gb99dms-max12res-frames",
            {"set": "small", "burn_in": 1e-5, "tilt": 8.0, "forcefield": ["gb99dms"], "max_residues": 12},
        ),
        (
            "replixdb-remd-large-burn0-tilt1-ff14sbonlysc-gb99dms-frames",
            {"set": "large", "burn_in": 0.0, "tilt": 1.0, "forcefield": ["ff14sbonlysc", "gb99dms"]},
        ),
    ],
)
def test_dataset_name_round_trip(name, params):
    assert parse_dataset_name(name) == {"forcefield": None, "max_residues": None, **params}
    assert dataset_name(params) == name


@pytest.mark.parametrize(
    "bad",
    [
        "replixdb-small-burn0p1-tilt4-frames",
        "replixdb-remd-small-burn0.1-tilt4-frames",
        "replixdb-remd-small-burn0p1-tilt4-intervals",
        "replixdb-remd-small-tilt4-frames",
        "replixdb-remd-Small-burn0p1-tilt4-frames",
        "replixdb-remd-small-burn0p1-stride2-tilt4-frames",
        "replixdb-remd-small-burn0p1-stridex-tilt4-frames",
        "replixdb-remd-small-burninf-tilt4-frames",
        "replixdb-remd-small-burn0p10-tilt4-frames",
        "replixdb-remd-small-burn0p1-tilt4-x-frames",
        "replixdb-remd-small-burn0p1-tilt4-max0res-frames",
        "replixdb-remd-small-burn0p1-tilt4-max02res-frames",
        "replixdb-remd-small-burn0p1-tilt4-max2res-gb99dms-frames",
        "replixdb-remd-small-burn0p1-tilt4-gb99dms-ff14sbonlysc-frames",
        "replixdb-remd-small-burn0p1-tilt4-gb99dms-gb99dms-frames",
    ],
)
def test_malformed_dataset_name(bad):
    with pytest.raises(ValueError, match="not a dataset name"):
        parse_dataset_name(bad)


def test_dataset_name_refuses_lossy_values():
    with pytest.raises(ValueError, match="survive"):
        dataset_name({"set": "small", "burn_in": 0.123456789, "tilt": 1.0})


def test_load_by_name_checks_build_params(tmp_path):
    params = {"set": "small", "burn_in": 0.1, "tilt": 4.0, "seed": 42, "forcefield": None}
    write_ragged_array_dir(tmp_path / dataset_name(params), NUM_SHARDS, K, build_params=params)
    shards = load_replixdb_dataset(tmp_path, "replixdb-remd-small-burn0p1-tilt4-frames")
    assert shards.build_params == params
    assert len(shards.paths) == NUM_SHARDS
    # a directory renamed to another build's name is refused: the name is checked against the shards
    (tmp_path / "replixdb-remd-small-burn0p1-tilt4-frames").rename(
        tmp_path / "replixdb-remd-small-burn0p1-tilt8-frames"
    )
    with pytest.raises(ValueError, match="tilt"):
        load_replixdb_dataset(tmp_path, "replixdb-remd-small-burn0p1-tilt8-frames")
    with pytest.raises(FileNotFoundError, match="tilt8"):
        load_replixdb_dataset(tmp_path, "replixdb-remd-small-burn0p1-tilt4-frames")


def test_a_subset_does_not_load_as_the_full_dataset(tmp_path):
    """A filtered build names its filter; under the full dataset's name it is refused, and the other way round."""
    full = {"set": "small", "burn_in": 0.1, "tilt": 8.0, "seed": 42, "forcefield": None, "max_residues": None}
    for filtered in ({**full, "max_residues": 2}, {**full, "forcefield": ["gb99dms"]}):
        name = dataset_name(filtered)
        write_ragged_array_dir(tmp_path / name, NUM_SHARDS, K, build_params=filtered)
        assert load_replixdb_dataset(tmp_path, name).build_params == filtered
        (tmp_path / name).rename(tmp_path / dataset_name(full))
        with pytest.raises(ValueError, match="max_residues|forcefield"):
            load_replixdb_dataset(tmp_path, dataset_name(full))
        shutil.rmtree(tmp_path / dataset_name(full))
    write_ragged_array_dir(tmp_path / dataset_name(full), NUM_SHARDS, K, build_params=full)
    (tmp_path / dataset_name(full)).rename(tmp_path / dataset_name({**full, "max_residues": 2}))
    with pytest.raises(ValueError, match="max_residues"):
        load_replixdb_dataset(tmp_path, dataset_name({**full, "max_residues": 2}))


def test_a_build_from_before_the_filters_loads_as_unfiltered(tmp_path):
    """A build whose ``build_params`` have no ``max_residues`` (made before the option) is an unfiltered one."""
    old = {"set": "small", "burn_in": 0.1, "tilt": 8.0, "seed": 42, "forcefield": None}
    write_ragged_array_dir(tmp_path / dataset_name(old), NUM_SHARDS, K, build_params=old)
    assert load_replixdb_dataset(tmp_path, "replixdb-remd-small-burn0p1-tilt8-frames").build_params == old


def test_num_residues_counts_amino_acids_over_the_chains():
    assert [num_residues(s) for s in ("H-G-OH", "Ac-AAAKH-NH2", "Ac-AAAKH-NH2_Ac-CDPDP-NHMe")] == [1, 5, 10]
    with pytest.raises(ValueError, match="not <N-terminus>"):
        num_residues("sys0-0")


def test_constant_fields(ragged_dir):
    """A field listed in ``constant_fields`` is stored once and loads broadcast to (K,); shards must agree on them."""
    for b in range(NUM_SHARDS):
        path = ragged_dir / f"{b:05d}.npz"
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files if k != "temperature"}
        np.savez(path, **arrays, temperature=np.float32(310), constant_fields=np.array(["temperature"]))
    shards = load_ragged_array_shards(ragged_dir)
    assert shards.fields == ("simulation_id", "replica", "frame", "temperature")
    assert shards.constant_fields == ("temperature",)
    arrays = shards.load(3)
    assert arrays["temperature"].shape == (K,)
    assert not arrays["temperature"].flags.writeable  # a view of the one stored value
    sample = _first_sample(shards)
    assert (sample["temperature"].shape, sample["temperature"].dtype, float(sample["temperature"])) == (
        (),
        np.float32,
        310.0,
    )
    assert "temperature" not in shards.load(3, ("frame",))
    with np.load(ragged_dir / "00002.npz") as z:
        arrays = {k: z[k] for k in z.files if k != "constant_fields"}
    np.savez(ragged_dir / "00002.npz", **{**arrays, "temperature": np.full(K, 310, np.float32)})
    with pytest.raises(RuntimeError, match="holds fields"):
        shards.load(2)
    with np.load(ragged_dir / "00000.npz") as z:
        arrays = {k: z[k] for k in z.files}
    np.savez(ragged_dir / "00000.npz", **{**arrays, "constant_fields": np.array(["pressure"])})
    with pytest.raises(ValueError, match="constant fields"):
        load_ragged_array_shards(ragged_dir)
