"""The transform chain, in its one valid order, and the same composition for a single system."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from md_dataloaders.cache.topology import BuildTopology, build_topology
from md_dataloaders.permutations.by_residue import ATOM_KEYS, FLIP_SUFFIX
from md_dataloaders.topology.read import Topology, read_topology
from md_dataloaders.transforms.compose import Compose
from md_dataloaders.transforms.pad import Pad
from md_dataloaders.transforms.pose import AtomNoise, RotoTranslate, Standardize
from md_dataloaders.transforms.static import (
    ComposeEncodings,
    ComposePermutations,
    EnergyTables,
    ShuffleChains,
    parse_atom_key,
)

PADDING_KEYS = ("max_atoms", "max_residues")
REQUIRED_SETTINGS = ("normalization_std", "padding", "return_permutations")
OPTIONAL_SETTINGS = ("return_encodings", "shuffle_chains", "roto_translation", "atom_noise_max_nm")
ALL_ATOM_KEYS = (*ATOM_KEYS, *(f"{key}{FLIP_SUFFIX}" for key in ATOM_KEYS))  # every atom permutation and its reverse


def permutation_keys(return_permutations: bool | Sequence[str]) -> tuple[str, ...] | None:
    """The atom permutations ``return_permutations`` asks for: all (``True``), none (``False``: None) or those named.

    Raises:
        ValueError: A sequence that names none (``False`` is how to ask for none), a string (a sequence of keys is
            wanted), or a name that is not an atom permutation key.
    """
    if isinstance(return_permutations, bool):
        return ALL_ATOM_KEYS if return_permutations else None
    if isinstance(return_permutations, str):
        raise ValueError(f"return_permutations must be a sequence of keys, got the string {return_permutations!r}")
    keys = tuple(return_permutations)
    if not keys:
        raise ValueError("return_permutations names no key: pass False for no permutations")
    for key in keys:
        parse_atom_key(key)
    return keys


def check_transform_settings(settings: Mapping[str, Any]) -> None:
    """Check :func:`build_transform`'s settings on their own, before any build is read.

    Raises:
        ValueError: A setting is unknown or a required one missing (``return_permutations`` has no default: composing
            every permutation costs about three times one, so the choice is the caller's), ``padding`` is malformed,
            a key is not an atom permutation key, the pose settings are inconsistent, or noise is asked for without
            encodings.
    """
    known = (*REQUIRED_SETTINGS, *OPTIONAL_SETTINGS)
    if unknown := [key for key in settings if key not in known]:
        raise ValueError(f"unknown transform settings {unknown}: there are {known}")
    if missing := [key for key in REQUIRED_SETTINGS if key not in settings]:
        raise ValueError(f"the transform needs {missing} (required: {REQUIRED_SETTINGS})")
    if not float(settings["normalization_std"]) > 0:
        raise ValueError(f"normalization_std must be positive, got {settings['normalization_std']}")
    padding = settings["padding"]
    if not isinstance(padding, Mapping) or sorted(padding) != sorted(PADDING_KEYS):
        raise ValueError(f"padding must give exactly {PADDING_KEYS}, got {padding!r}")
    permutation_keys(settings["return_permutations"])
    RotoTranslate(**(settings.get("roto_translation") or {}))
    if settings.get("atom_noise_max_nm") is not None and not settings.get("return_encodings", True):
        raise ValueError("atom_noise_max_nm records its scale in the residue encodings: it needs return_encodings")


def build_transform(
    topologies: Sequence[BuildTopology],
    *,
    normalization_std: float,
    padding: Mapping[str, int],
    return_permutations: bool | Sequence[str],
    return_encodings: bool = True,
    shuffle_chains: bool = False,
    roto_translation: Mapping[str, Any] | None = None,
    atom_noise_max_nm: float | None = None,
    energy_params: Sequence[Mapping[int, Any]] | None = None,
    energy_spec: Any = None,
) -> Compose:
    """The step stream's ``transform``: every step in the order the others rely on.

    ``[ShuffleChains] -> [ComposeEncodings] -> [ComposePermutations] -> Standardize -> RotoTranslate -> [AtomNoise]
    -> Pad``: the chain order is drawn before anything is composed from it, coordinates are standardised before the pose
    and the noise, and nothing follows the padding.

    Args:
        topologies: One per build of the stream, in the mix's order (``source_idx``), with the cache types
            ``atom_type``, ``atom_residue``, ``residue_type`` and ``permutations`` loaded.
        normalization_std: Standardisation std, in the shards' units (nm).
        padding: ``{"max_atoms", "max_residues"}``: the atom and residue counts every sample is padded to.
        return_permutations: The permutations of a sample (required). ``True``: every atom permutation
            (:data:`md_dataloaders.permutations.by_residue.ATOM_KEYS` and each one's ``_flip``, 32 in all) and the
            residue permutations; a sequence of atom permutation keys: those, and the residue permutations;
            ``False``: none.
        return_encodings: Whether a sample carries its atom and residue encodings (needed with ``atom_noise_max_nm``,
            which records its scale among them).
        shuffle_chains: Present a two-chain system's chains in a random order.
        roto_translation: :class:`RotoTranslate`'s arguments: ``box_constraint`` (the box the rotation is redrawn to
            fit, standardised units; ``None``: no box), ``translation`` (``"none"``, ``"com_noise"`` or ``"box"``),
            ``max_tries`` (rotation redraws with a box) and ``rotate`` (``False``: no rotation). ``None``: a
            uniform random rotation, no box, no translation.
        atom_noise_max_nm: Gaussian coordinate noise of scale ``U[0, max]`` nm (:class:`AtomNoise`); ``None``: none.
        energy_params: Per build, its energy parameters by simulation configuration index
            (:func:`md_dataloaders.energy.params.load_energy_params`): a sample then carries its system's replix
            tables for ``energy_spec`` (:func:`md_dataloaders.energy.params.energy_spec`), its chains in the order it
            presents them (``energy_tables``; :class:`EnergyTables`). ``None``: no energy tables.
        energy_spec: The replix spec of every system of the stream, with ``energy_params``.

    Raises:
        ValueError: A topology lacks a cache type the chain reads, ``padding`` is malformed, a system does not fit
            it, a key is not an atom permutation key, the pose settings are inconsistent, or noise is asked for
            without encodings.
    """
    topologies = tuple(topologies)
    check_transform_settings(
        {
            "normalization_std": normalization_std,
            "padding": padding,
            "return_permutations": return_permutations,
            "return_encodings": return_encodings,
            "shuffle_chains": shuffle_chains,
            "roto_translation": roto_translation,
            "atom_noise_max_nm": atom_noise_max_nm,
        }
    )
    max_atoms, max_residues = int(padding["max_atoms"]), int(padding["max_residues"])
    for topology in topologies:
        topology.check_fits(max_atoms, max_residues)
    steps: list[Any] = [ShuffleChains(topologies)] if shuffle_chains else []
    if return_encodings:
        steps.append(ComposeEncodings(topologies))
    if (atom_keys := permutation_keys(return_permutations)) is not None:
        steps.append(ComposePermutations(topologies, atom_keys))
    if (energy_params is None) != (energy_spec is None):
        raise ValueError("energy_params and energy_spec go together")
    if energy_params is not None:
        steps.append(EnergyTables(topologies, tuple(dict(p) for p in energy_params), energy_spec))
    steps += [Standardize(normalization_std), RotoTranslate(**(roto_translation or {}))]
    if atom_noise_max_nm is not None:
        steps.append(AtomNoise(atom_noise_max_nm, normalization_std))
    steps.append(Pad(max_atoms, max_residues))
    return Compose(tuple(steps))


def compose_system(topology: Topology, temperature: float, return_permutations: bool | Sequence[str]) -> dict[str, Any]:
    """The unpadded encodings and permutations of one system, as :func:`build_transform`'s chain composes them.

    For a system outside any build (a held-out one): ``{"atom": {"encodings", "permutations"}, "residue": {...}}``,
    its chains in ``topology``'s order and ``temperature`` (K) on every residue. ``return_permutations`` is
    :func:`build_transform`'s (``False``: no ``"permutations"``).
    """
    topologies = (build_topology(["system"], [topology]),)
    sample = {"seq_idx": np.int32(0), "temperature": np.float32(temperature)}
    sample = ComposeEncodings(topologies)(sample, None)
    if (atom_keys := permutation_keys(return_permutations)) is not None:
        sample = ComposePermutations(topologies, atom_keys)(sample, None)
    return {level: sample[level] for level in ("atom", "residue")}


def system_from_pdb(
    pdb_path: str | Path, temperature: float, return_permutations: bool | Sequence[str]
) -> dict[str, Any]:
    """:func:`compose_system` of the system in the PDB at ``pdb_path``, its chains in the file's order."""
    return compose_system(read_topology(pdb_path), temperature, return_permutations)
