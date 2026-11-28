"""ManyPeptidesMD's held-out evaluation data: the subsampled val / test trajectories of the Hub release.

The release (``transferable-samplers/many-peptides-md``) holds one npz per held-out peptide,
``trajectories_subsampled/<split>/<n>AA/<sequence>_subsampled.npz``: ``positions`` ``(frames, atoms, 3)`` float32 nm
of one 310 K trajectory, subsampled, and the TICA model fitted on the full trajectory (``tica_projection``,
``tica_mean``, ``tica_dim``). They are small enough to load directly, so they are not built into ragged-array shards:
:func:`download_manypeptides_eval` fetches them under a local root (the release's layout) and
:func:`load_manypeptides_eval` reads one peptide. Sequences are the release's one-letter strings (``"AL"``), not the
``H-<sequence>-OH`` of the training build's ``simulations.json``.
"""

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from md_dataloaders.sources.download import fetch_dir
from md_dataloaders.sources.manypeptides.pdbs import download_manypeptides_pdbs, manypeptides_pdb_path
from md_dataloaders.sources.source import HeldOut, HeldOutSystem, Tica

REPO_ID = "transferable-samplers/many-peptides-md"
EVAL_DIR = "trajectories_subsampled"
SPLITS = ("val", "test")
TEMPERATURE = 310.0  # K, every trajectory of the release

# Length of ``tica_mean`` per held-out peptide in the release as of 2025-12-15, when the 8AA TICA models (fitted on
# a CA-only atom selection until then, not the paper's) were replaced: a file with another length is a stale download.
TICA_MEAN_SHAPES = {
    "test": {
        "AA": 34,
        "CE": 61,
        "CL": 72,
        "DG": 34,
        "DI": 72,
        "FK": 159,
        "HL": 126,
        "HM": 126,
        "IK": 111,
        "IM": 97,
        "KG": 61,
        "LE": 84,
        "MQ": 97,
        "NA": 51,
        "NC": 61,
        "PG": 42,
        "PY": 126,
        "QR": 142,
        "RL": 142,
        "RT": 111,
        "SS": 34,
        "TD": 51,
        "VF": 126,
        "VS": 51,
        "WA": 142,
        "WH": 237,
        "WQ": 196,
        "WS": 142,
        "YC": 111,
        "YQ": 142,
        "ARIP": 369,
        "CCVH": 318,
        "CIPQ": 318,
        "DEMT": 271,
        "DMTL": 294,
        "EHQW": 613,
        "FESD": 318,
        "FYYY": 798,
        "GCDE": 189,
        "GDTI": 208,
        "GGRS": 208,
        "HEAV": 318,
        "HQVS": 343,
        "HYGW": 613,
        "ITYL": 424,
        "KKAP": 343,
        "KLLR": 514,
        "KRWN": 684,
        "NCFG": 294,
        "NEVI": 318,
        "PQIF": 453,
        "QAKR": 424,
        "QWNL": 546,
        "RLMM": 483,
        "SHKS": 318,
        "SVND": 228,
        "TAPF": 318,
        "TMWC": 453,
        "VPFY": 514,
        "WNMA": 453,
        "ANKSMIEA": 1077,
        "CGSWHKQR": 1753,
        "CLCCGQWN": 1317,
        "DDRDTEQT": 1170,
        "DGVAHALS": 903,
        "EKYYWMQT": 2187,
        "FWRVDHDM": 2122,
        "GNDLVTVI": 1032,
        "HWHSLICK": 1933,
        "IDHRQLKW": 2187,
        "IFGWVYTG": 1638,
        "ISKCKNGE": 1123,
        "KRRGFFLE": 2058,
        "MAPQTIAT": 1032,
        "MRDPVLFA": 1527,
        "MWNSTEMI": 1527,
        "MYGRNCYM": 1695,
        "NHQYGSDP": 1267,
        "NKEKFFQH": 2058,
        "NPCLCYML": 1420,
        "PGESTAES": 745,
        "PLFHVMYV": 1872,
        "PPWRECNN": 1695,
        "PYIRNCVE": 1582,
        "SPHKMRLC": 1582,
        "SQQKVAFE": 1368,
        "VWIPVIDT": 1527,
        "WDLIQFRQ": 2187,
        "WTYAFAHS": 1753,
        "YFPHAGYT": 1638,
    },
    "val": {
        "AL": 61,
        "EC": 61,
        "FT": 111,
        "GQ": 51,
        "HV": 111,
        "ND": 61,
        "PF": 126,
        "RS": 97,
        "WI": 196,
        "WY": 259,
        "CAVQ": 249,
        "CVNR": 369,
        "EDWY": 579,
        "GNFL": 343,
        "ISDT": 228,
        "KHAP": 369,
        "KHGM": 369,
        "LFTE": 396,
        "PMWS": 453,
        "YRIQ": 579,
        "AHKILWHG": 1812,
        "AMYNLMIR": 1695,
        "DQNVCCME": 1123,
        "IVTVAYFP": 1473,
        "PYTQVRPC": 1527,
        "QDFKRNIR": 1995,
        "QTHSSDEF": 1267,
        "SMFNWLKY": 2122,
        "TGEAGKSH": 903,
        "WCEPGLDW": 1695,
    },
}

SEQUENCES = {split: tuple(shapes) for split, shapes in TICA_MEAN_SHAPES.items()}  # the release's, in its order


@dataclass(frozen=True)
class ManyPeptidesEval:
    """One held-out peptide: ``positions`` ``(frames, atoms, 3)`` float32 nm at ``temperature`` K, and its TICA model.

    The TICA model is ``tica_projection`` ``(features, components)`` and ``tica_mean`` ``(features,)`` float64, with
    ``tica_dim`` the number of components to keep.
    """

    sequence: str
    split: str
    positions: np.ndarray = field(compare=False, repr=False)
    tica_projection: np.ndarray = field(compare=False, repr=False)
    tica_mean: np.ndarray = field(compare=False, repr=False)
    tica_dim: int
    temperature: float = TEMPERATURE


def manypeptides_eval_path(root: str | Path, sequence: str, split: str) -> Path:
    """The npz of held-out ``sequence`` of ``split`` under ``root`` (the release's layout).

    Raises:
        ValueError: ``split`` is not one of :data:`SPLITS`.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    return Path(root) / EVAL_DIR / split / f"{len(sequence)}AA" / f"{sequence}_subsampled.npz"


def download_manypeptides_eval(root: str | Path) -> None:
    """Download the release's ``trajectories_subsampled/`` into ``root``, unless ``root`` already holds it."""

    def fill(tmp: Path) -> None:
        from huggingface_hub import snapshot_download

        scratch = tmp / "download"
        snapshot_download(
            repo_id=REPO_ID, repo_type="dataset", local_dir=str(scratch), allow_patterns=[f"{EVAL_DIR}/*"]
        )
        for child in (scratch / EVAL_DIR).iterdir():  # the splits
            child.rename(tmp / child.name)
        shutil.rmtree(scratch)

    fetch_dir(Path(root) / EVAL_DIR, fill)


def load_manypeptides_eval(root: str | Path, sequence: str, split: str) -> ManyPeptidesEval:
    """Held-out ``sequence`` of ``split`` (``"val"`` or ``"test"``) from the release copy under ``root``.

    Raises:
        ValueError: ``split`` is not one of :data:`SPLITS`, or the file's TICA model is not the release's current
            one (:data:`TICA_MEAN_SHAPES`; download it again).
        FileNotFoundError: ``root`` has no such peptide in that split (see :func:`download_manypeptides_eval`).
    """
    path = manypeptides_eval_path(root, sequence, split)
    if not path.is_file():
        raise FileNotFoundError(f"no ManyPeptidesMD {split} data for {sequence!r}: {path} not found")
    with np.load(path) as npz:
        positions, tica_mean = npz["positions"], npz["tica_mean"]
        tica_projection, tica_dim = npz["tica_projection"], int(npz["tica_dim"])
    expected = TICA_MEAN_SHAPES[split].get(sequence)
    if expected is not None and tica_mean.shape[0] != expected:
        raise ValueError(
            f"{path}: tica_mean has {tica_mean.shape[0]} features, the release's has {expected}: a download from "
            f"before the TICA models were corrected (2025-12-15); delete {Path(root) / EVAL_DIR} and download again "
            f"(https://huggingface.co/datasets/{REPO_ID})"
        )
    return ManyPeptidesEval(sequence, split, positions, tica_projection, tica_mean, tica_dim)


def load_held_out(root: str | Path, split: str, sequence: str) -> HeldOutSystem:
    """Held-out ``sequence`` of ``split`` with its PDB, downloading the release's files under ``root`` if missing."""
    download_manypeptides_eval(root)
    download_manypeptides_pdbs(root, [split])
    data = load_manypeptides_eval(root, sequence, split)
    tica = Tica(data.tica_projection, data.tica_mean, data.tica_dim)
    return HeldOutSystem(data.positions, data.temperature, manypeptides_pdb_path(root, split, sequence), tica)


HELD_OUT = HeldOut(SEQUENCES, "manypeptides", load_held_out)
