"""ReplixDB (``transferable-samplers/ReplixDB``) builds of ragged-array shards, named by their parameters.

The shards are :mod:`ragged_array`'s. A build's directory is named from the parameters that decide which frames it
holds (:func:`dataset_name`, e.g. ``replixdb-remd-small-burn0p1-tilt8-frames``; a subset names its filter,
``replixdb-remd-small-burn0p1-tilt8-max2res-frames``); :func:`load_replixdb_dataset` takes that name, parses it back
and requires the shards' ``build_params`` to match, so the name a config gives is checked against the data rather
than trusted. The per-simulation metadata (sequence, simulation configuration, COM restraint radius) is the build's
``simulations.json`` (:mod:`md_dataloaders.sources.simulations`).
"""

from pathlib import Path
from typing import Any

from md_dataloaders.format.ragged_array import RaggedArrayShards, load_ragged_array_shards
from md_dataloaders.sources.source import AttributeRanges, SetSizes

FORCEFIELDS = ("ff14sbonlysc", "gb99dms")  # the release's index.csv forcefields
ATTRIBUTE_RANGES = AttributeRanges(
    temperature_k=(295.0, 1000.0),  # the ladders' span
    frame_max=249,  # 250 frames per replica, short and long protocol alike
    com_r0_max_nm=6.134,  # the theoretical maximum over all sets (small's largest is 3.09)
    max_chains=2,
)
SET_SIZES = {"small": SetSizes(max_atoms=258, max_residues=10)}  # measured on replixdb-remd-small-burn0p1-tilt8-frames
PROTOCOLS = ("short", "long")  # up to / over SHORT_PROTOCOL_MAX_RESIDUES (simulation_cfg)
SHORT_PROTOCOL_MAX_RESIDUES = 24  # larger systems ran the long protocol (2x the run, frames half as often)
CHAIN_SEPARATOR = "_"  # a system's name joins its chains' (``Ac-AAAKH-NH2_Ac-CDPDP-NHMe``), in the PDB's chain order
_PREFIX, _SUFFIX = "replixdb-remd-", "-frames"
_MAX, _RES = "max", "res"  # the residue filter's token: max<N>res
_FORM = (
    "replixdb-remd-<set>-burn<B>-tilt<T>[-<forcefield>...][-max<N>res]-frames "
    "(e.g. replixdb-remd-small-burn0p1-tilt8-frames)"
)


def simulation_cfg(forcefield: str, system: str) -> str:
    """The simulation configuration (an ``md_dataloaders.simulation_cfgs.SIMULATION_CFGS`` name) of ``system`` run
    with ``forcefield``: ``replixdb-<forcefield>-<protocol>``, the protocol ``long`` for a system of more than
    :data:`SHORT_PROTOCOL_MAX_RESIDUES` amino acids, else ``short``."""
    protocol = "long" if num_residues(system) > SHORT_PROTOCOL_MAX_RESIDUES else "short"
    return f"replixdb-{forcefield}-{protocol}"


def cfg_forcefield(simulation_cfg: str) -> str:
    """The ``index.csv`` forcefield of a ReplixDB simulation configuration ``replixdb-<forcefield>-<protocol>``.

    Raises:
        ValueError: ``simulation_cfg`` is not of that form.
    """
    parts = simulation_cfg.split("-")
    if len(parts) != 3 or parts[0] != "replixdb" or parts[1] not in FORCEFIELDS or parts[2] not in PROTOCOLS:
        raise ValueError(f"{simulation_cfg!r} is not replixdb-<{'|'.join(FORCEFIELDS)}>-<{'|'.join(PROTOCOLS)}>")
    return parts[1]


def num_residues(sequence: str) -> int:
    """The amino acids of the system named ``sequence``, over all its chains (capping groups are not counted).

    A chain is named ``<N-terminus>-<one-letter sequence>-<C-terminus>`` (``Ac-AAAKH-NH2``, ``H-G-OH``).

    Raises:
        ValueError: A chain's name is not of that form.
    """
    total = 0
    for chain in sequence.split(CHAIN_SEPARATOR):
        parts = chain.split("-")
        if len(parts) != 3 or not (parts[1].isascii() and parts[1].isalpha() and parts[1].isupper()):
            raise ValueError(f"chain {chain!r} of {sequence!r} is not <N-terminus>-<sequence>-<C-terminus>")
        total += len(parts[1])
    return total


def _tag(x: float) -> str:
    """``x`` as ``%g`` with ``p`` for the decimal point (``0.1`` -> ``0p1``)."""
    return f"{x:g}".replace(".", "p")


def _untag(tag: str) -> float | None:
    """The number a :func:`_tag` wrote, None if ``tag`` is not exactly what :func:`_tag` gives for it."""
    if "." in tag:
        return None
    try:
        x = float(tag.replace("p", "."))
    except ValueError:
        return None
    return x if x == x and abs(x) != float("inf") and _tag(x) == tag else None


def dataset_name(params: dict[str, Any]) -> str:
    """The directory name of a build with ``params``.

    ``set``, ``burn_in`` and ``tilt`` always; ``forcefield`` (the force fields kept, None: all) and ``max_residues``
    (the largest system kept, None: all) when the build is filtered. The name is
    ``replixdb-remd-<set>-burn<burn_in>-tilt<tilt>[-<forcefield>...][-max<N>res]-frames``, numbers as ``%g`` with ``p``
    for the decimal point (``burn0p1``); an infinite tilt (the coldest rung only) is ``tiltinf``. The build script
    names its output with this.

    Raises:
        ValueError: A value does not survive the name (it could not be checked against the build exactly).
    """
    forcefield, max_residues = params.get("forcefield"), params.get("max_residues")
    tokens = [params["set"], f"burn{_tag(params['burn_in'])}", f"tilt{_tag(params['tilt'])}"]
    tokens += [] if forcefield is None else list(forcefield)
    tokens += [] if max_residues is None else [f"{_MAX}{max_residues}{_RES}"]
    name = f"{_PREFIX}{'-'.join(tokens)}{_SUFFIX}"
    want = {
        "set": params["set"],
        "burn_in": params["burn_in"],
        "tilt": params["tilt"],
        "forcefield": None if forcefield is None else list(forcefield),
        "max_residues": max_residues,
    }
    if parse_dataset_name(name) != want:
        raise ValueError(f"{want} do not survive the name {name}")
    return name


def parse_dataset_name(name: str) -> dict[str, Any]:
    """The build parameters a :func:`dataset_name` names.

    That is ``{"set", "burn_in", "tilt", "forcefield", "max_residues"}``, the last two None for an unfiltered build.

    Raises:
        ValueError: ``name`` is not of that form.
    """
    bad = ValueError(f"{name!r} is not a dataset name of the form {_FORM}")
    if not (name.startswith(_PREFIX) and name.endswith(_SUFFIX)):
        raise bad
    body = name[len(_PREFIX) : -len(_SUFFIX)]
    # the optional filters, from the right: a number's tag may itself hold a "-" (burn1e-05)
    max_residues = None
    rest, _, last = body.rpartition("-")
    count = last[len(_MAX) : -len(_RES)]
    if last.startswith(_MAX) and last.endswith(_RES) and count.isascii() and count.isdigit():
        if str(int(count)) != count or int(count) == 0:
            raise bad
        body, max_residues = rest, int(count)
    forcefields: list[str] = []
    while body.rpartition("-")[2] in FORCEFIELDS:
        body, _, last = body.rpartition("-")
        forcefields.insert(0, last)
    if forcefields != sorted(set(forcefields)):
        raise bad
    set_, _, rest = body.partition("-")  # rest: burn<B>-tilt<T>
    burn, _, tilt_tag = rest.rpartition("-tilt")
    burn_in = _untag(burn.removeprefix("burn"))
    tilt = float("inf") if tilt_tag == "inf" else _untag(tilt_tag)  # tiltinf: the coldest rung only
    if not (set_.isascii() and set_.isalpha() and set_.islower()) or not burn.startswith("burn"):
        raise bad
    if burn_in is None or tilt is None:
        raise bad
    return {
        "set": set_,
        "burn_in": burn_in,
        "tilt": tilt,
        "forcefield": forcefields or None,
        "max_residues": max_residues,
    }


def load_replixdb_dataset(root: str | Path, name: str) -> RaggedArrayShards:
    """The build named ``name`` under ``root``.

    This is :func:`load_ragged_array_shards` of ``root / name`` with ``expect`` the parameters parsed from the name,
    so a directory whose shards were built otherwise (other settings, or a subset under the full dataset's name) is
    refused.

    Raises:
        ValueError: ``name`` is malformed, or the shards' ``build_params`` differ from it.
        FileNotFoundError: No such directory (the error lists the dataset names under ``root``).
    """
    expect = parse_dataset_name(name)
    path = Path(root) / name
    if not path.is_dir():
        found = sorted(p.name for p in Path(root).glob("replixdb-*") if p.is_dir())
        raise FileNotFoundError(f"no dataset {name} under {root}; there are {found}")
    return load_ragged_array_shards(path, expect=expect)
