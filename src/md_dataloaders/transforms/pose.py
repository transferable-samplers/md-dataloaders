"""Per-frame transforms: standardisation, the random pose, coordinate noise.

Every random draw comes from the ``rng`` the stream passes with the sample, so the augmentations replay on a resume
and do not depend on the worker count.
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from md_dataloaders.transforms.compose import with_residue_encodings

TRANSLATIONS = ("none", "com_noise", "box")


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """A uniformly random 3x3 rotation matrix, float64: one draw of four normals, normalised to a unit quaternion.

    The same draw and matrix as ``scipy.spatial.transform.Rotation.random(1, random_state=rng)``.
    """
    x, y, z, w = (q := rng.normal(size=(1, 4))[0]) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


@dataclass(frozen=True)
class Standardize:
    """Subtract the centroid (the unweighted mean of the atoms), divide by ``std`` (in the shards' units)."""

    std: float

    def __call__(self, sample: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        """Transform ``sample`` (``rng``: the sample's generator)."""
        x = sample["x"]
        return {**sample, "x": (x - x.mean(axis=0, keepdims=True)) / np.float32(self.std)}


@dataclass(frozen=True)
class RotoTranslate:
    """Uniform random rotation, then a translation.

    ``box_constraint`` (the half-width of a box, standardised units): redraw the rotation up to ``max_tries`` times
    until the frame fits ``[-box_constraint, box_constraint]^3`` (``translation="box"``: its extent fits
    ``2 * box_constraint``), keeping the best draw, and set ``box_fallback`` (bool) when none fits: the frame is
    kept, for the caller to mask. ``translation``: ``"none"``, ``"com_noise"`` (Gaussian, std
    ``1 / sqrt(num_atoms)``; no box) or ``"box"`` (uniform over the shifts that keep the frame in the box; fallback:
    bounding box centred). ``rotate=False`` is the held-out pose (the frame's own orientation is the only draw).
    """

    box_constraint: float | None = None
    translation: str = "none"
    max_tries: int = 16
    rotate: bool = True

    def __post_init__(self) -> None:
        if self.translation not in TRANSLATIONS:
            raise ValueError(f"translation must be one of {TRANSLATIONS}, got {self.translation!r}")
        if self.translation == "box" and self.box_constraint is None:
            raise ValueError("translation='box' needs a box (box_constraint)")
        if self.translation == "com_noise" and self.box_constraint is not None:
            raise ValueError("translation='com_noise' is not supported with a box (box_constraint): it could leave it")

    def _rotate(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if not self.rotate:
            return x
        return x @ random_rotation(rng).astype(x.dtype)

    def _size(self, x: np.ndarray) -> float:
        if self.translation == "box":
            return float((x.max(axis=0) - x.min(axis=0)).max()) / 2
        return float(np.abs(x).max())

    def __call__(self, sample: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        """Transform ``sample`` (``rng``: the sample's generator)."""
        x = sample["x"]
        if self.box_constraint is None:
            x = self._rotate(x, rng)
            if self.translation == "com_noise":
                x = x + rng.standard_normal((1, 3)).astype(x.dtype) * np.float32(1 / math.sqrt(x.shape[0]))
            return {**sample, "x": x}
        best, best_size = x, float("inf")
        for _ in range(self.max_tries if self.rotate else 1):
            candidate = self._rotate(x, rng)
            size = self._size(candidate)
            if size < best_size:
                best, best_size = candidate, size
            if size <= self.box_constraint:
                break
        fallback = best_size > self.box_constraint
        if self.translation == "box":
            if fallback:
                best = best - (best.max(axis=0) + best.min(axis=0)) / 2
            else:
                lo, hi = -self.box_constraint - best.min(axis=0), self.box_constraint - best.max(axis=0)
                best = best + rng.uniform(lo.astype(np.float64), hi.astype(np.float64)).astype(best.dtype)
        return {**sample, "x": best, "box_fallback": np.asarray(fallback)}


@dataclass(frozen=True)
class AtomNoise:
    """Gaussian coordinate noise of scale ``sigma ~ U[0, max_noise_nm]`` nm.

    ``sigma`` is recorded in nm as ``residue.encodings.noise_scale``. On standardised coordinates: ``std`` in nm.
    After :class:`ComposeEncodings`.
    """

    max_noise_nm: float
    std: float

    def __call__(self, sample: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
        """Transform ``sample`` (``rng``: the sample's generator)."""
        x = sample["x"]
        sigma = np.float32(rng.uniform()) * np.float32(self.max_noise_nm)
        noise = rng.standard_normal(x.shape).astype(x.dtype)
        x = x + noise * np.float32(sigma / np.float32(self.std))
        num_residues = sample["residue"]["encodings"]["aa_type"].shape[0]
        return with_residue_encodings({**sample, "x": x}, noise_scale=np.full((num_residues,), sigma, np.float32))
