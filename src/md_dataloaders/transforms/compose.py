"""Chaining transforms, the sample layout they share, and the chain's fingerprint."""

import dataclasses
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from md_dataloaders.cache.topology import BuildTopology

HIERARCHICAL_KEYS = ("atom", "residue")
CHAIN_SWAP = "chain_swap"  # 0-d bool: the sample's two chains are presented in the other order (ShuffleChains)


def merge(sample: dict[str, Any], new: Mapping[str, Any], key: str) -> dict[str, Any]:
    """``new``'s levels under ``sample[level][key]``, copying the levels it touches."""
    out = {**sample}
    for level in HIERARCHICAL_KEYS:
        if level in new:
            out[level] = {**(out.get(level) or {}), key: new[level]}
    return out


def with_residue_encodings(sample: dict[str, Any], **extra: np.ndarray) -> dict[str, Any]:
    """``sample`` with ``extra`` added to ``residue.encodings``."""
    residue = sample["residue"]
    return {**sample, "residue": {**residue, "encodings": {**residue["encodings"], **extra}}}


@dataclass(frozen=True)
class Compose:
    """Run ``transforms`` in order, passing each the same ``rng``."""

    transforms: tuple[Any, ...]

    def __call__(self, sample: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        """Transform ``sample`` (``rng``: the sample's generator)."""
        for t in self.transforms:
            sample = t(sample, rng)
        return sample

    def fingerprint(self) -> str:
        """Hash of the chain: its steps, their settings and the contents of the build topologies they read.

        To record with a stream's step and compare on resume: a change means the samples are no longer the same.
        """
        parts = []
        for t in self.transforms:
            settings = []
            for f in dataclasses.fields(t):
                value = getattr(t, f.name)
                if isinstance(value, tuple) and value and all(isinstance(v, BuildTopology) for v in value):
                    value = tuple(v.fingerprint() for v in value)
                settings.append(f"{f.name}={value!r}")
            parts.append(f"{type(t).__name__}({', '.join(settings)})")
        return hashlib.sha1("|".join(parts).encode(), usedforsecurity=False).hexdigest()[:16]
