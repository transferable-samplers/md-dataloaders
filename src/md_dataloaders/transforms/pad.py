"""Padding a sample to fixed sizes, and the step stream's ``batch`` hook."""

from dataclasses import dataclass
from typing import Any

import numpy as np

# What a batch holds (stack_batch): everything else a sample carries (its build's per-sample fields, ``sequence``,
# ``chain_swap``) is dropped. A new key a transform adds for the batch goes here, or into ``attributes``.
BATCH_KEYS = (
    "x",
    "source_idx",
    "seq_idx",
    "atom",
    "residue",
    "attributes",
    "energy_tables",
)


def _pad(a: np.ndarray, n: int, value: float = 0, what: str = "") -> np.ndarray:
    if a.shape[0] > n:
        raise ValueError(f"{what} has {a.shape[0]} tokens, more than the padded {n}")
    if a.shape[0] == n:
        return a
    return np.concatenate([a, np.full((n - a.shape[0], *a.shape[1:]), value, a.dtype)])


def _pad_arange(a: np.ndarray, n: int, what: str) -> np.ndarray:
    if a.shape[0] > n:
        raise ValueError(f"{what} has {a.shape[0]} tokens, more than the padded {n}")
    start = int(a.max()) + 1
    return np.concatenate([a, np.arange(start, start + n - a.shape[0], dtype=a.dtype)])


@dataclass(frozen=True)
class Pad:
    """Pad a sample to fixed sizes, with masks.

    ``x`` is zero padded to ``num_atoms``. Per level (``atom`` to ``num_atoms``, ``residue`` to ``num_residues``):
    encodings are padded with 0 and permutations continued by an arange from their max + 1; any other key of a level
    is dropped. ``mask`` is true on a level's real
    tokens: the atoms of ``x``, and the residues its encodings or permutations hold (a sample with neither has no
    residue mask). ``attributes`` (one value per sample) are kept as they are. A frame with more tokens than its padded
    size raises, naming the sequence.
    """

    num_atoms: int
    num_residues: int

    def __call__(self, sample: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        """Transform ``sample`` (``rng``: the sample's generator)."""
        seq = sample.get("sequence", "?")
        out = {**sample, "x": _pad(sample["x"], self.num_atoms, 0, f"{seq}: x")}
        for level, n in (("atom", self.num_atoms), ("residue", self.num_residues)):
            data, padded = sample.get(level) or {}, {}
            if "mask" in data:
                raise ValueError(f"{seq}: {level} is already padded (has a mask)")
            if data.get("encodings") is not None:
                padded["encodings"] = {k: _pad(v, n, 0, f"{seq}: {level}.{k}") for k, v in data["encodings"].items()}
            if data.get("permutations") is not None:
                perms = data["permutations"]
                padded["permutations"] = {k: _pad_arange(v, n, f"{seq}: {level}.{k}") for k, v in perms.items()}
            arrays = [*(data.get("encodings") or {}).values(), *(data.get("permutations") or {}).values()]
            num_tokens = sample["x"].shape[0] if level == "atom" else arrays[0].shape[0] if arrays else None
            if num_tokens is not None:
                padded["mask"] = np.arange(n) < num_tokens
            out[level] = padded
        return out


def _stack(samples: list[Any]) -> Any:
    if isinstance(samples[0], dict):
        return {k: _stack([s[k] for s in samples]) for k in samples[0]}
    return np.stack(samples)


def stack_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """The step stream's ``batch`` hook: keep :data:`BATCH_KEYS`, stack every leaf on a new leading axis."""
    return _stack([{k: s[k] for k in BATCH_KEYS if k in s} for s in samples])
