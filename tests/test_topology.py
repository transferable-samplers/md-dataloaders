"""Topology reading, the vocabularies, permutations and the preprocessing cache, on the fixture PDBs.

``fixtures/golden.npz`` holds what the parent repo's preprocessing gave for the same PDBs before it moved here
(``helpers/preprocessing/make_md_dataloaders_golden.py`` there): residue ids, residue positions, chains and the old
permutations, which read ``c2n`` over the whole system (so with the chains in the other order).
"""

import dataclasses
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("openmm")

from md_dataloaders.cache import topology as cache
from md_dataloaders.cache.topology import (
    TYPES,
    build_topology,
    load_build_topology,
    read_chain_topologies,
    read_system_chains,
)
from md_dataloaders.encodings.names import aa_type_of, atom_type_of, encode
from md_dataloaders.encodings.vocab import ATOM_NAMES, ATOM_TYPE, NUM_AA_TYPES, NUM_SORTED_ATOM_NAMES
from md_dataloaders.format.ragged_array import load_ragged_array_shards
from md_dataloaders.permutations.by_residue import (
    GLOBAL_TYPES,
    LOCAL_KEYS,
    VARIANTS,
    atom_permutation,
    chain_permutations,
)
from md_dataloaders.sources import SOURCES, load_topology
from md_dataloaders.sources.manypeptides.pdbs import plain_sequence
from md_dataloaders.sources.replixdb import FORCEFIELDS
from md_dataloaders.sources.replixdb.pdbs import chain_names
from md_dataloaders.sources.simulations import load_simulations
from md_dataloaders.testing import write_ragged_array_dir
from md_dataloaders.topology.read import read_topology, split_chains

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN = np.load(FIXTURES / "golden.npz")
NAMES = [str(n) for n in GOLDEN["names"]]
REPLIXDB = [n for n in NAMES if n.startswith("replixdb/")]
MANYPEPTIDES = [n for n in NAMES if n.startswith("manypeptides/")]
PATHS = [[FIXTURES / "pdbs" / f"{n}.pdb"] for n in NAMES]
CHAIN_NAMES = [chain_names(n.split("/")[1]) for n in NAMES]  # a system's chains by name, as ReplixDB joins them


def topology_of(name):
    return read_topology(FIXTURES / "pdbs" / f"{name}.pdb")


def test_vocab():
    assert len(set(ATOM_NAMES)) == len(ATOM_NAMES)
    assert 0 not in ATOM_TYPE.values()
    assert list(ATOM_NAMES[:NUM_SORTED_ATOM_NAMES]) == sorted(ATOM_NAMES[:NUM_SORTED_ATOM_NAMES])
    assert NUM_AA_TYPES == 63
    with pytest.raises(KeyError, match="not in the atom vocabulary"):
        atom_type_of("HH31")


@pytest.mark.parametrize("name", NAMES)
def test_encode(name):
    t = topology_of(name)
    e = encode(t)
    assert e["atom_type"].dtype == e["residue_type"].dtype == np.int16
    assert tuple(ATOM_NAMES[i - 1] for i in e["atom_type"]) == t.atom_name  # an id is the atom's name
    for r in range(t.num_residues):  # and identifies the atom within its residue
        ids = e["atom_type"][t.atom_residue == r]
        assert len(set(ids.tolist())) == len(ids)
    assert np.array_equal(e["residue_type"], GOLDEN[f"{name}|aa_type"])
    assert np.array_equal(t.atom_residue + 1, GOLDEN[f"{name}|aa_pos"])
    assert np.array_equal(t.residue_chain + 1, GOLDEN[f"{name}|chain_idx"])


def test_read_names_are_openmms():
    t = topology_of("manypeptides/YNGHACA")  # the file says HIE and H1 / H2 / H3
    assert "HIS" in t.residue_name
    assert "HIE" not in t.residue_name
    assert [
        n for n, r in zip(t.atom_name, t.atom_residue, strict=True) if r == 0 and n.startswith("H") and len(n) <= 2
    ][:3] == ["H", "H2", "H3"]
    caps = topology_of("replixdb/Ac-AAAKH-NH2_Ac-CDPDP-NHMe")
    assert caps.num_chains == 2
    assert {"ACE", "NH2", "NME"} <= set(caps.residue_name)


def test_aa_type_of():
    assert aa_type_of("ALA", {"N", "H", "CA"}) == 1
    assert aa_type_of("ALA", {"N", "H", "H2", "H3"}) == 21
    assert aa_type_of("ALA", {"O", "OXT"}) == 41
    assert (aa_type_of("ACE", ()), aa_type_of("NH2", ()), aa_type_of("NME", ())) == (61, 62, 63)
    with pytest.raises(ValueError, match="both termini free"):
        aa_type_of("GLY", {"H2", "OXT"})
    with pytest.raises(KeyError, match="residue vocabulary"):
        aa_type_of("HYP", ())


def test_split_chains():
    t = topology_of("replixdb/Ac-C-OH_Ac-H-OH")
    first, second = split_chains(t)
    assert (first.num_atoms, second.num_atoms) == (18, 24)
    assert first.num_chains == second.num_chains == 1
    assert first.atom_name + second.atom_name == t.atom_name
    assert second.atom_residue[0] == 0
    assert second.residue_name == ("ACE", "HIS")
    assert split_chains(first)[0].same_names(first)


@pytest.mark.parametrize("name", NAMES)
def test_permutations_match_the_old_ones(name):
    t = topology_of(name)
    chains = split_chains(t)
    locals_, heads = zip(*(chain_permutations(c) for c in chains), strict=True)
    for local, chain in zip(locals_, chains, strict=True):  # each order is a permutation of the chain's atoms
        assert all(sorted(local[key].tolist()) == list(range(chain.num_atoms)) for key in LOCAL_KEYS)
    starts = np.concatenate([[0], np.cumsum([c.num_atoms for c in chains])])
    order = list(range(len(chains)))[::-1]  # the chains presented in the other order
    stored = np.concatenate([np.arange(starts[c], starts[c + 1]) for c in order])  # presented atom -> stored atom
    for g in GLOBAL_TYPES:
        for v in VARIANTS:
            n2c = atom_permutation(locals_, heads, ("n2c", "n2c"), g, v)
            assert n2c.dtype == np.int32
            assert np.array_equal(n2c, GOLDEN[f"{name}|perm|atom|n2c_{g}_{v}"])
            c2n = atom_permutation([locals_[c] for c in order], [heads[c] for c in order], ("c2n", "c2n"), g, v)
            assert np.array_equal(stored[c2n], GOLDEN[f"{name}|perm|atom|c2n_{g}_{v}"])
    with pytest.raises(ValueError, match="expected one chain"):
        chain_permutations(topology_of("replixdb/Ac-C-OH_Ac-H-OH"))


def _counted(calls):
    def chain_topologies():
        calls.append(1)
        return read_chain_topologies(NAMES, CHAIN_NAMES, PATHS)

    return chain_topologies


def _files(path):
    return sorted(p.name for p in path.iterdir())


def test_cache_roundtrip_and_selective_rebuild(tmp_path):
    calls = []
    loaded = load_build_topology(tmp_path, "b1", NAMES, CHAIN_NAMES, _counted(calls))
    assert calls == [1]
    assert _files(tmp_path) == sorted(f"{t}.npz" for t in TYPES)
    assert loaded.sequences == tuple(NAMES)
    assert loaded.chains == tuple(sorted({c for names in CHAIN_NAMES for c in names}))
    assert int(loaded.system_atoms.max()) == 153
    i = NAMES.index("replixdb/Ac-C-OH_Ac-H-OH")
    rows = loaded.chain_rows(i)
    assert [loaded.chains[r] for r in rows] == ["Ac-C-OH", "Ac-H-OH"]
    assert np.diff(loaded.atom_offsets)[rows].tolist() == [18, 24]
    assert loaded.system_chains[NAMES.index("manypeptides/AC")].tolist()[1] == -1
    # what a chain's row holds is what its topology gives directly
    chain = split_chains(topology_of(NAMES[i]))[1]
    span = slice(loaded.atom_offsets[rows[1]], loaded.atom_offsets[rows[1] + 1])
    assert np.array_equal(loaded.arrays["atom_type"]["values"][span], encode(chain)["atom_type"])
    assert np.array_equal(loaded.arrays["atom_residue"]["values"][span], chain.atom_residue)
    local, head = chain_permutations(chain)
    assert all(np.array_equal(loaded.arrays["permutations"][k][span], local[k]) for k in LOCAL_KEYS)
    assert int(loaded.arrays["permutations"]["heads"][rows[1]]) == head

    again = load_build_topology(tmp_path, "b1", NAMES, CHAIN_NAMES, _counted(calls))
    assert calls == [1]  # a complete cache reads no PDB
    assert again.fingerprint() == loaded.fingerprint()

    stamps = {t: (tmp_path / f"{t}.npz").stat().st_mtime_ns for t in TYPES}
    (tmp_path / "residue_type.npz").unlink()
    again = load_build_topology(tmp_path, "b1", NAMES, CHAIN_NAMES, _counted(calls))
    assert calls == [1, 1]
    assert again.fingerprint() == loaded.fingerprint()
    assert all((tmp_path / f"{t}.npz").stat().st_mtime_ns == stamps[t] for t in TYPES if t != "residue_type")


def test_cache_loads_only_the_types_asked_for(tmp_path):
    calls = []
    few = load_build_topology(tmp_path, "b1", NAMES, CHAIN_NAMES, _counted(calls), types=("atom_type",))
    assert _files(tmp_path) == ["atom_type.npz", "layout.npz"]  # layout always; nothing else is built
    assert sorted(few.arrays) == ["atom_type", "layout"]
    few.require("atom_type")
    with pytest.raises(ValueError, match=r"\['permutations'\] were not loaded"):
        few.require("atom_type", "permutations")
    (tmp_path / "permutations.npz").write_bytes(b"not an npz: must not be read")
    load_build_topology(tmp_path, "b1", NAMES, CHAIN_NAMES, _counted(calls), types=("atom_type",))
    assert calls == [1]
    (tmp_path / "permutations.npz").unlink()
    more = load_build_topology(tmp_path, "b1", NAMES, CHAIN_NAMES, _counted(calls), types=("permutations",))
    assert calls == [1, 1]
    assert _files(tmp_path) == ["atom_type.npz", "layout.npz", "permutations.npz"]
    assert sorted(more.arrays) == ["layout", "permutations"]
    assert few.fingerprint() != more.fingerprint()
    with pytest.raises(ValueError, match="unknown preprocessing types"):
        load_build_topology(tmp_path, "b1", NAMES, CHAIN_NAMES, _counted(calls), types=("bonds",))


def test_cache_is_stale_for_another_build_version_or_chain_list(tmp_path, monkeypatch):
    calls = []
    load_build_topology(tmp_path, "b1", NAMES, CHAIN_NAMES, _counted(calls))
    load_build_topology(tmp_path, "b2", NAMES, CHAIN_NAMES, _counted(calls))
    assert calls == [1, 1]
    load_build_topology(tmp_path, "b2", NAMES[:3], CHAIN_NAMES[:3], _counted(calls))
    assert calls == [1, 1, 1]
    before = {t: (tmp_path / f"{t}.npz").stat().st_mtime_ns for t in TYPES}
    bumped = dataclasses.replace(cache.TOPOLOGY_TYPES["permutations"], version=99)
    monkeypatch.setitem(cache.TOPOLOGY_TYPES, "permutations", bumped)
    load_build_topology(tmp_path, "b2", NAMES[:3], CHAIN_NAMES[:3], _counted(calls))
    assert calls == [1, 1, 1, 1]
    assert [t for t in TYPES if (tmp_path / f"{t}.npz").stat().st_mtime_ns != before[t]] == ["permutations"]


def test_check_fits_and_in_memory_topology():
    in_memory = build_topology(NAMES, [topology_of(n) for n in NAMES])
    assert len(in_memory.chains) == sum(len(c) for c in CHAIN_NAMES)  # nothing shared between systems
    in_memory.check_fits(153, 14)
    with pytest.raises(ValueError, match="1 systems exceed max_atoms=152"):
        in_memory.check_fits(152, 14)
    with pytest.raises(ValueError, match="1 systems exceed"):
        in_memory.check_fits(153, 13)


def test_chains_must_agree_between_systems_and_configurations():
    pdb = lambda n: FIXTURES / "pdbs" / "replixdb" / f"{n}.pdb"  # noqa: E731
    chains = read_system_chains("s", ["a", "b"], [pdb("Ac-C-OH_Ac-H-OH")])
    assert [c.num_atoms for c in chains] == [18, 24]
    with pytest.raises(ValueError, match="has 2 chains, its name 1"):
        read_system_chains("s", ["a"], [pdb("Ac-C-OH_Ac-H-OH")])
    with pytest.raises(ValueError, match="name different atoms"):
        read_system_chains("s", ["a"], [pdb("H-G-NH2"), pdb("H-I-NH2")])
    with pytest.raises(FileNotFoundError):
        read_system_chains("s", ["a"], [])
    with pytest.raises(ValueError, match="chain X has different atoms or residues in s1 and s2"):
        read_chain_topologies(["s1", "s2"], [["X"], ["X"]], [[pdb("H-G-NH2")], [pdb("H-I-NH2")]])
    with pytest.raises(ValueError, match="has 3 chains"):
        load_build_topology("unused", "b", ["s"], [["a", "b", "c"]], dict)


def test_replixdb_topology(tmp_path):
    sequences = [n.split("/")[1] for n in REPLIXDB]
    for ff in FORCEFIELDS:  # the PDB folder of each configuration the build cycles through
        (tmp_path / "root" / "pdbs" / "small" / ff).mkdir(parents=True)
        for s in sequences:
            shutil.copy(FIXTURES / "pdbs" / "replixdb" / f"{s}.pdb", tmp_path / "root" / "pdbs" / "small" / ff)
    atoms = {n.split("/")[1]: topology_of(n).num_atoms for n in REPLIXDB}
    # three configurations, so Ac-AH-NHMe's simulations 1 and 11 differ in forcefield (PDB folder)
    rx_cfgs = ("replixdb-ff14sbonlysc-long", "replixdb-ff14sbonlysc-short", "replixdb-gb99dms-short")
    write_ragged_array_dir(tmp_path / "build", 12, 4, sequences=sequences, atom_counts=atoms, cfgs=rx_cfgs)
    shards = load_ragged_array_shards(tmp_path / "build")
    simulations = load_simulations(shards)
    topology = load_topology(SOURCES["replixdb"], shards, simulations, tmp_path / "root", workers=2)
    assert (tmp_path / "build" / "preprocessing_cache" / "permutations.npz").is_file()
    assert topology.sequences == simulations.sequences == tuple(sorted(sequences))
    assert int((topology.system_chains[:, 1] >= 0).sum()) == sum("_" in s for s in sequences)
    assert topology.system_atoms.tolist() == [atoms[s] for s in topology.sequences]
    assert topology.chains == tuple(sorted({c for s in sequences for c in chain_names(s)}))
    # a configuration whose PDB names other atoms is refused (Ac-AH-NHMe: simulations 1 and 11, two configurations)
    shutil.copy(FIXTURES / "pdbs" / "replixdb" / "H-I-NH2.pdb", tmp_path / "root/pdbs/small/gb99dms/Ac-AH-NHMe.pdb")
    with pytest.raises(ValueError, match="Ac-AH-NHMe: .* name different atoms"):
        load_topology(SOURCES["replixdb"], shards, simulations, tmp_path / "root", cache_dir=tmp_path / "other")


def test_manypeptides_topology(tmp_path):
    plain = [n.split("/")[1] for n in MANYPEPTIDES]
    (tmp_path / "root" / "pdbs" / "train").mkdir(parents=True)
    for s in plain:
        shutil.copy(FIXTURES / "pdbs" / "manypeptides" / f"{s}.pdb", tmp_path / "root" / "pdbs" / "train")
    sequences = [f"H-{s}-OH" for s in plain]
    assert [plain_sequence(s) for s in sequences] == plain
    with pytest.raises(ValueError, match="H-<sequence>-OH"):
        plain_sequence("AK")
    atoms = {f"H-{n.split('/')[1]}-OH": topology_of(n).num_atoms for n in MANYPEPTIDES}
    write_ragged_array_dir(tmp_path / "build", 7, 4, sequences=sequences, atom_counts=atoms)
    shards = load_ragged_array_shards(tmp_path / "build")
    topology = load_topology(
        SOURCES["manypeptides"], shards, load_simulations(shards), tmp_path / "root", types=("atom_type",)
    )
    assert topology.chains == topology.sequences
    assert int(topology.system_residues.max()) == 8
    assert sorted(p.stem for p in (tmp_path / "build" / "preprocessing_cache").iterdir()) == ["atom_type", "layout"]
