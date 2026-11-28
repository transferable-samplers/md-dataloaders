"""Atom and residue permutations: the orders an autoregressive model reads a system in.

A permutation reads every chain in a direction (``n2c``: N- to C-terminus, ``c2n``), residue by residue. Within a
residue the atoms follow :data:`md_dataloaders.permutations.residue_defs.PERMUTATION_DEFS`: backbone atoms before the
side chain, the side chain (``standard``, or ``variant``: rings and branches reversed), backbone atoms after it.
``residue-by-residue`` keeps each residue's atoms together; ``backbone-first`` puts the heavy backbone atoms of every
residue first, then every residue's backbone hydrogens and side chain.

What is stored is per chain (:func:`chain_permutations`): the chain's atoms in each of the eight
``<direction>_<global type>_<variant>`` orders (:data:`LOCAL_KEYS`). A system's permutation is assembled from its
chains' (:func:`atom_permutation`) for the order the chains are presented in and a direction per presented chain, so
a dimer has four direction combinations (:data:`DIRECTION_KEYS`, ``<first chain>.<second chain>``); a monomer has the
same four keys, the second direction unused.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from itertools import product

import numpy as np

from md_dataloaders.cache.store import CacheType, ragged_int16
from md_dataloaders.permutations.residue_defs import PERMUTATION_DEFS
from md_dataloaders.topology.read import Topology

DIRECTIONS = ("n2c", "c2n")
GLOBAL_TYPES = ("residue-by-residue", "backbone-first")
VARIANTS = ("standard", "variant")
LOCAL_KEYS = tuple(f"{d}_{g}_{v}" for d, g, v in product(DIRECTIONS, GLOBAL_TYPES, VARIANTS))
MAX_CHAINS = 2
DIRECTION_KEYS = tuple(".".join(ds) for ds in product(DIRECTIONS, repeat=MAX_CHAINS))
ATOM_KEYS = tuple(f"{dk}_{g}_{v}" for dk, g, v in product(DIRECTION_KEYS, GLOBAL_TYPES, VARIANTS))
FLIP_SUFFIX = "_flip"  # a key's reverse: f"{key}{FLIP_SUFFIX}"


def _residue_order(residue_name: str, names: Sequence[str], direction: str, variant: str) -> tuple[list[int], ...]:
    """A residue's atoms (indices into ``names``) placed before the side chain, in it, and after it."""
    index = {name: i for i, name in enumerate(names)}
    if residue_name in PERMUTATION_DEFS["caps"]:
        return [index[name] for name in PERMUTATION_DEFS["caps"][residue_name][direction]], [], []
    if residue_name not in PERMUTATION_DEFS["sidechain"]:
        raise KeyError(f"residue {residue_name!r} has no permutation definition")
    sidechain = PERMUTATION_DEFS["sidechain"][residue_name]
    side_names = sidechain["standard"]
    if variant == "variant":
        side_names = sidechain.get("ring_reverse", sidechain.get("branch_order_reverse", side_names))
    backbone = PERMUTATION_DEFS["backbone"][direction]
    before = [index[name] for name in backbone["before_sidechain"] if name in index]  # a residue lacks some
    after = [index[name] for name in backbone["after_sidechain"] if name in index]
    return before, [index[name] for name in side_names], after


def chain_permutations(chain: Topology) -> tuple[dict[str, np.ndarray], int]:
    """A chain's atoms in each of :data:`LOCAL_KEYS`' orders, and its heavy backbone atom count.

    Returns ``(local, head)``. ``local[key]`` is ``(atoms,)`` int16: the chain's atoms (indices within the chain) in
    ``key``'s order. ``head``: how many atoms open the chain's ``backbone-first`` orders (its heavy backbone atoms, a
    capping group's heavy atoms included).

    Raises:
        KeyError: A residue has no definition, or lacks an atom its side-chain definition names.
        ValueError: ``chain`` has several chains (:func:`md_dataloaders.topology.read.split_chains` first), or an
            order is not a permutation of its atoms (the definitions do not cover a residue).
    """
    if chain.num_chains != 1:
        raise ValueError(f"expected one chain, got {chain.num_chains}")
    names = chain.atom_name
    atom_starts = np.searchsorted(chain.atom_residue, np.arange(chain.num_residues + 1))
    residues = range(chain.num_residues)
    local, num_head = {}, 0
    for direction, variant in product(DIRECTIONS, VARIANTS):
        by_residue, head, tail = [], [], []
        for r in residues if direction == "n2c" else reversed(residues):
            first = int(atom_starts[r])
            residue_names = names[first : atom_starts[r + 1]]
            before, side, after = (
                [first + i for i in part]
                for part in _residue_order(chain.residue_name[r], residue_names, direction, variant)
            )
            by_residue += before + side + after
            head += [a for a in before + after if not names[a].startswith("H")]
            tail += [a for a in before if names[a].startswith("H")] + side
            tail += [a for a in after if names[a].startswith("H")]
        for global_type, order in (("residue-by-residue", by_residue), ("backbone-first", head + tail)):
            if sorted(order) != list(range(chain.num_atoms)):
                raise ValueError(
                    f"{direction}_{global_type}_{variant} is not a permutation of the chain's atoms: the definitions "
                    f"do not cover residues {list(chain.residue_name)}"
                )
            local[f"{direction}_{global_type}_{variant}"] = np.array(order, dtype=np.int16)
        num_head = len(head)
    return local, num_head


def atom_permutation(
    chains: Sequence[Mapping[str, np.ndarray]],
    heads: Sequence[int],
    directions: Sequence[str],
    global_type: str,
    variant: str,
) -> np.ndarray:
    """A system's atom permutation, int32, from its chains' orders.

    ``chains[p]`` / ``heads[p]``: the :func:`chain_permutations` of the ``p``-th chain as presented, read in
    ``directions[p]``. Indices are into the system's atoms with the chains in that order.
    """
    blocks, start = [], 0
    for position, local in enumerate(chains):
        block = local[f"{directions[position]}_{global_type}_{variant}"]
        blocks.append(block.astype(np.int32) + np.int32(start))
        start += block.shape[0]
    if global_type == "residue-by-residue":
        return np.concatenate(blocks)
    return np.concatenate(
        [b[:h] for b, h in zip(blocks, heads, strict=True)] + [b[h:] for b, h in zip(blocks, heads, strict=True)]
    )


def residue_permutation(chain_sizes: Sequence[int], directions: Sequence[str]) -> np.ndarray:
    """The residue permutation, int32, of chains of ``chain_sizes`` residues (in presented order)."""
    blocks, start = [], 0
    for position, size in enumerate(chain_sizes):
        block = np.arange(start, start + size, dtype=np.int32)
        blocks.append(block if directions[position] == "n2c" else block[::-1])
        start += size
    return np.concatenate(blocks)


def _defs_hash() -> str:
    payload = json.dumps(PERMUTATION_DEFS, sort_keys=True)
    return hashlib.sha1(payload.encode(), usedforsecurity=False).hexdigest()[:16]


def _permutations(chains: Sequence[Topology]) -> dict[str, np.ndarray]:
    locals_, heads = zip(*(chain_permutations(t) for t in chains), strict=True) if len(chains) else ((), ())
    return {
        "heads": np.array(heads, np.int16),
        **{key: ragged_int16([local[key] for local in locals_]) for key in LOCAL_KEYS},
    }


# ``permutations``: the eight orders of :func:`chain_permutations` (int16, ragged over atoms, indices within the
# chain) and ``heads`` ``(C,)`` int16.
CACHE_TYPES = (CacheType("permutations", 2, _defs_hash, _permutations),)
