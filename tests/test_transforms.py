"""The numpy transform chain: the pose and noise draws of the parent's old chain (``fixtures/golden.npz``), the static
attributes for either chain order, padding, and batches independent of the Grain worker count."""

import itertools
import pickle
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("openmm")

from md_dataloaders.cache.topology import build_topology
from md_dataloaders.encodings.vocab import ATOM_NAMES
from md_dataloaders.format.ragged_array import load_ragged_array_shards
from md_dataloaders.permutations.by_residue import ATOM_KEYS, DIRECTION_KEYS, FLIP_SUFFIX
from md_dataloaders.sources.simulations import load_simulations
from md_dataloaders.streams.mixed_step_stream import LocalMixedStepStream, MixedStepSpec
from md_dataloaders.streams.step_stream import StepSpec
from md_dataloaders.testing import write_ragged_array_dir
from md_dataloaders.topology.read import read_topology
from md_dataloaders.transforms import build_transform, compose_system, stack_batch
from md_dataloaders.transforms.compose import Compose
from md_dataloaders.transforms.pad import Pad
from md_dataloaders.transforms.pose import AtomNoise, RotoTranslate, Standardize, random_rotation
from md_dataloaders.transforms.static import ComposeEncodings, ComposePermutations, ShuffleChains

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN = np.load(FIXTURES / "golden.npz")
NAMES = [str(n) for n in GOLDEN["names"]]
TOPOLOGIES = [read_topology(FIXTURES / "pdbs" / f"{n}.pdb") for n in NAMES]
TABLES = (build_topology(NAMES, TOPOLOGIES),)
DIMERS = [n for n, t in zip(NAMES, TOPOLOGIES, strict=True) if t.num_chains == 2]
ALL_KEYS = tuple(k + s for k in ATOM_KEYS for s in ("", FLIP_SUFFIX))
STD, SEED = 0.5, 7
POSES = {
    "plain": (None, "none", None),
    "com_noise": (None, "com_noise", None),
    "box": (2.0, "box", None),
    "tight_box": (0.3, "box", None),
    "fit": (2.0, "none", None),
    "noise": (None, "none", 0.8),
}


def sample_of(name, **extra):
    sample = {"x": GOLDEN[f"{name}|x"].copy(), "seq_idx": np.int32(NAMES.index(name)), "sequence": name}
    return {**sample, "temperature": np.float32(300), **extra}


def static(sample, keys=ALL_KEYS):
    return ComposePermutations(TABLES, keys)(ComposeEncodings(TABLES)(sample, None), None)


def _leaves(tree, path=""):
    if isinstance(tree, dict):
        return {p: v for k in tree for p, v in _leaves(tree[k], f"{path}/{k}").items()}
    return {path: tree}


def test_random_rotation_is_scipys_draw():
    R = random_rotation(np.random.default_rng(3))
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) > 0
    scipy = pytest.importorskip("scipy.spatial.transform")
    want = scipy.Rotation.random(1, random_state=np.random.default_rng(3)).as_matrix()[0]
    np.testing.assert_allclose(R, want, atol=1e-12)


@pytest.mark.parametrize("pose", POSES)
def test_pose_and_noise_match_the_old_chain(pose):
    half_box, translation, noise = POSES[pose]
    steps = [ComposeEncodings(TABLES), Standardize(STD), RotoTranslate(half_box, translation)]
    if noise is not None:
        steps.append(AtomNoise(noise / 10, STD))  # the old chain's scale was in Å
    for index, name in enumerate(NAMES):
        out = Compose(tuple(steps))(sample_of(name), np.random.default_rng([SEED, index]))
        assert out["x"].dtype == np.float32
        np.testing.assert_allclose(out["x"], GOLDEN[f"{name}|pose|{pose}|x"], rtol=1e-5, atol=1e-5, err_msg=name)
        if half_box is not None:
            assert bool(out["attributes"]["box_fallback"]) == bool(GOLDEN[f"{name}|pose|{pose}|box_fallback"])
        if noise is not None:
            noise_scale = out["attributes"]["noise_scale"]
            assert (noise_scale.shape, noise_scale.dtype) == ((), np.float32)
            golden = GOLDEN[f"{name}|pose|{pose}|noise_scale"]  # the old chain's, one per residue
            np.testing.assert_allclose(np.full(golden.shape, 10 * noise_scale), golden, rtol=1e-6)


def test_rotate_false_is_the_held_out_pose():
    x = np.random.default_rng(0).normal(size=(9, 3)).astype(np.float32)
    assert np.array_equal(RotoTranslate(rotate=False)({"x": x}, np.random.default_rng(0))["x"], x)
    with pytest.raises(ValueError, match="needs a box"):
        RotoTranslate(None, "box")


@pytest.mark.parametrize("name", NAMES)
def test_static_attributes_in_stored_order(name):
    out = static(sample_of(name))
    atom, residue = out["atom"], out["residue"]
    t = TOPOLOGIES[NAMES.index(name)]
    leaves = {k: v for level in (atom, residue) for group in level.values() for k, v in group.items()}
    assert all(v.dtype == np.int32 for v in leaves.values())
    assert tuple(ATOM_NAMES[i - 1] for i in atom["encodings"]["atom_type"]) == t.atom_name
    # the golden file keeps the torch reference's names: aa_pos is residue_idx, seq_len is global_num_residues
    for key, golden in (("residue_idx", "aa_pos"),):
        assert np.array_equal(atom["encodings"][key], GOLDEN[f"{name}|{golden}"])
    for key, golden in (("aa_type", "aa_type"), ("global_num_residues", "seq_len"), ("chain_idx", "chain_idx")):
        assert np.array_equal(residue["encodings"][key], GOLDEN[f"{name}|{golden}"]), key
    first = np.searchsorted(t.residue_chain, t.residue_chain)  # each residue's chain's first residue
    assert np.array_equal(atom["encodings"]["residue_idx_in_chain"], (t.atom_residue - first[t.atom_residue]) + 1)
    assert np.array_equal(residue["encodings"]["chain_num_residues"], np.bincount(t.residue_chain)[t.residue_chain])
    atom_chain = t.residue_chain[t.atom_residue]
    assert np.array_equal(
        atom["encodings"]["atom_idx_in_chain"], np.arange(t.num_atoms) - np.searchsorted(atom_chain, atom_chain) + 1
    )
    assert set(atom["permutations"]) == set(ALL_KEYS)
    assert set(residue["permutations"]) == set(DIRECTION_KEYS)
    for key in ATOM_KEYS:
        p = atom["permutations"][key]
        assert sorted(p.tolist()) == list(range(t.num_atoms))
        assert np.array_equal(atom["permutations"][key + FLIP_SUFFIX], p[::-1])
        directions, rest = key.split("_", 1)
        if directions == "n2c.n2c":
            assert np.array_equal(p, GOLDEN[f"{name}|perm|atom|n2c_{rest}"])
        if t.num_chains == 1:  # the second direction is unused
            first = directions.split(".")[0]
            assert np.array_equal(p, GOLDEN[f"{name}|perm|atom|{first}_{rest}"])
    assert np.array_equal(residue["permutations"]["n2c.n2c"], GOLDEN[f"{name}|perm|residue|n2c"])
    if t.num_chains == 1:
        assert np.array_equal(residue["permutations"]["c2n.n2c"], GOLDEN[f"{name}|perm|residue|c2n"])
    else:
        sizes = np.bincount(t.residue_chain)
        want = np.concatenate([np.arange(sizes[0]), np.arange(sizes[0], sizes.sum())[::-1]])
        assert np.array_equal(residue["permutations"]["n2c.c2n"], want)


def test_add_permutations_emits_only_the_keys_asked_for():
    keys = ("n2c.n2c_residue-by-residue_standard_flip", "c2n.n2c_backbone-first_variant")
    out = static(sample_of(NAMES[0]), keys)
    assert tuple(out["atom"]["permutations"]) == keys
    with pytest.raises(ValueError, match="not an atom permutation key"):
        ComposePermutations(TABLES, ("n2c_residue-by-residue_standard",))


class _Swap:
    """A generator whose only draw is ``integers(2)`` returning 1 (or 0)."""

    def __init__(self, value):
        self.value, self.draws = value, 0

    def integers(self, high):
        self.draws += 1
        return self.value


@pytest.mark.parametrize("name", DIMERS)
def test_shuffle_chains_presents_the_other_order(name):
    t = TOPOLOGIES[NAMES.index(name)]
    bounds = np.searchsorted(t.atom_residue, np.searchsorted(t.residue_chain, np.arange(3)))
    gather = np.concatenate([np.arange(bounds[1], bounds[2]), np.arange(bounds[0], bounds[1])])
    shuffle = ShuffleChains(TABLES)
    kept, swapped = shuffle(sample_of(name), _Swap(0)), shuffle(sample_of(name), _Swap(1))
    assert not kept["chain_swap"]
    assert swapped["chain_swap"]
    assert np.array_equal(kept["x"], GOLDEN[f"{name}|x"])
    assert np.array_equal(swapped["x"], GOLDEN[f"{name}|x"][gather])
    a, b = static(kept), static(swapped)
    # every atom keeps its name and its residue's id; residues are renumbered in the presented order
    assert tuple(ATOM_NAMES[i - 1] for i in b["atom"]["encodings"]["atom_type"]) == tuple(
        t.atom_name[i] for i in gather
    )
    sizes = np.bincount(t.residue_chain)
    residue_gather = np.concatenate([np.arange(sizes[0], sizes.sum()), np.arange(sizes[0])])
    assert np.array_equal(b["residue"]["encodings"]["aa_type"], a["residue"]["encodings"]["aa_type"][residue_gather])
    assert b["residue"]["encodings"]["chain_idx"].tolist() == [1] * sizes[1] + [2] * sizes[0]
    aa_of_atom = lambda s: s["residue"]["encodings"]["aa_type"][s["atom"]["encodings"]["residue_idx"] - 1]  # noqa: E731
    assert np.array_equal(aa_of_atom(b), aa_of_atom(a)[gather])
    assert np.array_equal(np.diff(b["atom"]["encodings"]["residue_idx"]) >= 0, np.ones(t.num_atoms - 1, bool))
    # a residue keeps its place in its chain and its chain's length, whichever chain is presented first
    assert np.array_equal(b["atom"]["encodings"]["residue_idx_in_chain"], a["atom"]["encodings"]["residue_idx_in_chain"][gather])
    assert np.array_equal(b["atom"]["encodings"]["atom_idx_in_chain"], a["atom"]["encodings"]["atom_idx_in_chain"][gather])
    assert b["residue"]["encodings"]["chain_num_residues"].tolist() == [sizes[1]] * sizes[1] + [sizes[0]] * sizes[0]
    # a permutation of the swapped sample visits the same atoms as the kept sample's with the directions exchanged,
    # chain by chain: the second stored chain first
    for key in ATOM_KEYS:
        (d0, d1), rest = key.split("_", 1)[0].split("."), key.split("_", 1)[1]
        visited = gather[b["atom"]["permutations"][key]]  # stored atom indices, in the swapped sample's order
        other = a["atom"]["permutations"][f"{d1}.{d0}_{rest}"]
        if rest.startswith("residue-by-residue"):
            want = np.concatenate([other[other >= bounds[1]], other[other < bounds[1]]])
            assert np.array_equal(visited, want), key
        assert sorted(visited.tolist()) == list(range(t.num_atoms))
    # the old c2n (the whole system read backwards) is the swapped sample's c2n.c2n
    for rest in ("residue-by-residue_standard", "backbone-first_variant"):
        assert np.array_equal(
            gather[b["atom"]["permutations"][f"c2n.c2n_{rest}"]], GOLDEN[f"{name}|perm|atom|c2n_{rest}"]
        )
    assert np.array_equal(residue_gather[b["residue"]["permutations"]["c2n.c2n"]], GOLDEN[f"{name}|perm|residue|c2n"])
    # swapping the swapped frame's chains back gives the frame
    back = np.concatenate([np.arange(bounds[2] - bounds[1], bounds[2]), np.arange(bounds[2] - bounds[1])])
    assert np.array_equal(swapped["x"][back], kept["x"])


def test_shuffle_chains_leaves_a_monomer_and_draws_nothing():
    rng = _Swap(1)
    out = ShuffleChains(TABLES)(sample_of("manypeptides/AC"), rng)
    assert rng.draws == 0
    assert not out["chain_swap"]
    assert np.array_equal(out["x"], GOLDEN["manypeptides/AC|x"])
    draws = [
        bool(ShuffleChains(TABLES)(sample_of(DIMERS[0]), np.random.default_rng(i))["chain_swap"]) for i in range(40)
    ]
    assert 8 < sum(draws) < 32


PADDING = {"max_atoms": 160, "max_residues": 16}


def chain(shuffle=True, keys=ALL_KEYS[:4], max_atoms=160, max_residues=16):
    return build_transform(
        TABLES,
        return_permutations=keys,
        normalization_std=STD,
        padding={"max_atoms": max_atoms, "max_residues": max_residues},
        shuffle_chains=shuffle,
        roto_translation={"box_constraint": 3.0, "translation": "box"},
        atom_noise_max_nm=0.1,
    )


def test_build_transform_fixes_the_order_and_checks_its_inputs():
    steps = [type(t) for t in chain().transforms]
    assert steps == [ShuffleChains, ComposeEncodings, ComposePermutations, Standardize, RotoTranslate, AtomNoise, Pad]
    plain = build_transform(TABLES, return_permutations=ALL_KEYS[:1], normalization_std=STD, padding=PADDING)
    assert [type(t) for t in plain.transforms] == [
        ComposeEncodings,
        ComposePermutations,
        Standardize,
        RotoTranslate,
        Pad,
    ]
    with pytest.raises(ValueError, match="1 systems exceed max_atoms=150"):
        chain(max_atoms=150)
    with pytest.raises(ValueError, match="not an atom permutation key"):
        chain(keys=("n2c",))
    with pytest.raises(ValueError, match="needs a box"):
        build_transform(
            TABLES,
            return_permutations=ALL_KEYS[:1],
            normalization_std=STD,
            padding=PADDING,
            roto_translation={"translation": "box"},
        )
    partial = (build_topology(NAMES, TOPOLOGIES, types=("atom_type", "atom_residue", "residue_type")),)
    with pytest.raises(ValueError, match="'permutations'.* were not loaded"):
        build_transform(partial, return_permutations=ALL_KEYS[:1], normalization_std=STD, padding=PADDING)


def test_compose_system_is_the_chains_composition():
    name = "replixdb/Ac-C-OH_Ac-H-OH"
    alone = compose_system(TOPOLOGIES[NAMES.index(name)], 310.0, ALL_KEYS[:3])
    in_build = static(sample_of(name, temperature=np.float32(310)), ALL_KEYS[:3])
    want, got = _leaves({k: in_build[k] for k in ("atom", "residue")}), _leaves(alone)
    assert want.keys() | {"/attributes/temperature", "/attributes/num_chains"} == got.keys()
    assert all(np.array_equal(want[k], got[k]) and want[k].dtype == got[k].dtype for k in want)
    assert (float(alone["attributes"]["temperature"]), int(alone["attributes"]["num_chains"])) == (310.0, 2)


def test_pad():
    name = "replixdb/H-G-NH2"  # 12 atoms, 2 residues
    out = chain()(sample_of(name, temperature=np.float32(300)), np.random.default_rng(0))
    assert out["x"].shape == (160, 3)
    assert np.all(out["x"][12:] == 0)
    assert out["atom"]["mask"].tolist() == [True] * 12 + [False] * 148
    assert out["residue"]["mask"].tolist() == [True] * 2 + [False] * 14
    assert out["atom"]["permutations"][ALL_KEYS[0]][12:].tolist() == list(range(12, 160))
    assert out["atom"]["encodings"]["atom_type"][12:].tolist() == [0] * 148
    assert out["residue"]["encodings"]["chain_idx"].tolist() == [1, 1] + [0] * 14
    small = Compose((ComposeEncodings(TABLES), Pad(8, 16)))
    with pytest.raises(ValueError, match="H-G-NH2: x has 12 tokens, more than the padded 8"):
        small(sample_of(name), np.random.default_rng(0))
    with pytest.raises(ValueError, match="already padded"):
        Pad(160, 16)(out, None)


def test_stack_batch_drops_identity_and_chain_swap():
    samples = [
        {
            "x": np.full((2, 3), i, np.float32),
            "sequence": "AK",
            "simulation_id": np.int64(i),
            "replica": np.int64(0),
            "frame": np.int64(i),
            "seq_idx": np.int32(i % 2),
            "source_idx": np.int16(0),
            "chain_swap": np.asarray(False),
            "attributes": {"box_fallback": np.asarray(i == 1)},
            "atom": {"mask": np.ones(2, bool)},
        }
        for i in range(3)
    ]
    batch = stack_batch(samples)
    assert set(batch) == {"x", "seq_idx", "source_idx", "attributes", "atom"}
    assert batch["x"].shape == (3, 2, 3)


def test_fingerprint_and_pickle():
    base = chain()
    assert base.fingerprint() == chain().fingerprint() == pickle.loads(pickle.dumps(base)).fingerprint()
    assert base.fingerprint() != chain(shuffle=False).fingerprint()
    assert base.fingerprint() != chain(keys=ALL_KEYS[:5]).fingerprint()
    assert base.fingerprint() != chain(max_atoms=161).fingerprint()
    other = (build_topology(NAMES[:-1], TOPOLOGIES[:-1]),)
    assert Compose((ComposeEncodings(TABLES),)).fingerprint() != Compose((ComposeEncodings(other),)).fingerprint()


@pytest.fixture(scope="module")
def mini_build(tmp_path_factory):
    """A build whose frames have the fixture systems' atom counts (the tables' sequences, in order)."""
    d = tmp_path_factory.mktemp("build")
    atoms = {n: t.num_atoms for n, t in zip(NAMES, TOPOLOGIES, strict=True)}
    write_ragged_array_dir(d, 17, 8, sequences=NAMES, atom_counts=atoms)
    shards = load_ragged_array_shards(d)
    assert load_simulations(shards).sequences == tuple(NAMES)  # seq_idx indexes TABLES
    return shards


@pytest.mark.parametrize("workers", [2, 4])
def test_real_hooks_worker_invariant(mini_build, workers):
    from md_dataloaders.streams.step_grain import mixed_step_grain_dataset

    mix = MixedStepSpec((StepSpec(mini_build, 8, num_streams=4, seed=1, enrich=load_simulations(mini_build)),))
    local = list(itertools.islice(LocalMixedStepStream(mix, chain(), stack_batch, 2), 6))
    it = iter(mixed_step_grain_dataset(mix, chain(), stack_batch, 2, num_workers=workers))
    try:
        grain = list(itertools.islice(it, 6))
    finally:
        it.close()
    for a, b in zip(local, grain, strict=True):
        la, lb = _leaves(a), _leaves(b)
        assert la.keys() == lb.keys()
        assert all(np.array_equal(la[k], lb[k], equal_nan=la[k].dtype.kind == "f") for k in la)  # x: NaN-free
    assert local[0]["x"].shape == (8, 160, 3)
    attributes = local[0]["attributes"]
    want = {"temperature", "frame", "simulation_cfg_idx", "com_r0_nm", "num_chains", "box_fallback", "noise_scale"}
    assert set(attributes) == want  # the last two: chain()'s box and noise
    assert all(v.shape == (8,) for v in attributes.values())
    assert not np.isnan(attributes["com_r0_nm"]).any()
    assert "chain_swap" not in local[0]
    assert local[0]["atom"]["encodings"]["atom_type"].max() <= len(ATOM_NAMES)


def test_return_permutations_and_encodings():
    """All 32 atom permutations, those named, or none; encodings or not; the masks come from the token counts."""
    name = DIMERS[0]
    kw = {"normalization_std": STD, "padding": PADDING}
    num_atoms = TOPOLOGIES[NAMES.index(name)].num_atoms
    draw = lambda **k: build_transform(TABLES, **kw, **k)(sample_of(name), np.random.default_rng(0))  # noqa: E731
    with pytest.raises(TypeError, match="return_permutations"):
        draw()  # no default: the choice is the caller's
    everything = draw(return_permutations=True)
    assert set(everything["atom"]["permutations"]) == set(ALL_KEYS)
    assert len(everything["atom"]["permutations"]) == 32
    assert len(everything["residue"]["permutations"]) == 4
    named = draw(return_permutations=ALL_KEYS[:2])
    assert list(named["atom"]["permutations"]) == list(ALL_KEYS[:2])
    bare = draw(return_permutations=False)
    assert "permutations" not in bare["atom"]
    assert "permutations" not in bare["residue"]
    assert bare["atom"]["encodings"].keys() == everything["atom"]["encodings"].keys()
    nothing = draw(return_permutations=False, return_encodings=False)
    assert set(nothing["atom"]) == {"mask"}
    assert nothing["residue"] == {}
    for out in (everything, named, bare, nothing):
        assert np.array_equal(out["atom"]["mask"], np.arange(PADDING["max_atoms"]) < num_atoms)
    assert np.array_equal(bare["residue"]["mask"], everything["residue"]["mask"])
    no_encodings = draw(return_permutations=True, return_encodings=False)
    assert np.array_equal(no_encodings["residue"]["mask"], everything["residue"]["mask"])
    with pytest.raises(ValueError, match="pass False for no permutations"):
        draw(return_permutations=[])
    no_encodings = draw(return_permutations=True, return_encodings=False, atom_noise_max_nm=0.1)
    assert "noise_scale" in no_encodings["attributes"]  # the noise needs no encodings
    with pytest.raises(ValueError, match="not an atom permutation key"):
        draw(return_permutations=["n2c_standard"])
    with pytest.raises(ValueError, match="got the string"):
        draw(return_permutations=ALL_KEYS[0])
    system = compose_system(TOPOLOGIES[NAMES.index(name)], 310.0, False)
    assert "permutations" not in system["atom"]
    assert "encodings" in system["residue"]
