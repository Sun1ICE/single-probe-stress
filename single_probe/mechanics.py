"""Plane-stress invariants and continuous critical-direction selection."""

from dataclasses import dataclass

import numpy as np

J = np.array([[1.0, -0.5, 0.0], [-0.5, 1.0, 0.0], [0.0, 0.0, 3.0]])


def von_mises(s):
    """Von Mises stress in the input units for (..., xx, yy, xy) physical stresses."""
    x, y, t = np.moveaxis(np.asarray(s), -1, 0)
    return np.sqrt(x * x + y * y - x * y + 3 * t * t)


def angles(magnitude=2000.0, full=False):
    """Global resultants at 15-degree intervals, in newtons."""
    theta = np.deg2rad(np.arange(0, 360 if full else 180, 15))
    return magnitude * np.column_stack((np.cos(theta), np.sin(theta)))


@dataclass(frozen=True)
class Peak:
    stress: float
    node: int
    direction: np.ndarray
    gap: float

    @property
    def angle(self):
        """Angle in degrees, modulo the sign ambiguity of a linear operator."""
        return float(np.rad2deg(np.arctan2(self.direction[1], self.direction[0])) % 180.0)


def critical(operator, rim, magnitude=2000.0):
    """Maximize rim stress over all global directions at a fixed resultant.

    The columns of operator[N,3,2] are stresses per newton along global X and Y.
    Supply a Boolean rim mask indexed in the original numbering.
    """
    A = np.asarray(operator, dtype=float)
    mask = np.asarray(rim)
    if (
        A.ndim != 3
        or A.shape[1:] != (3, 2)
        or mask.dtype.kind != "b"
        or mask.shape != (len(A),)
        or not mask.any()
        or not np.isfinite(A).all()
        or not np.isfinite(magnitude)
        or magnitude <= 0
    ):
        raise ValueError(
            "Expected a finite [N,3,2] operator, nonempty rim mask and positive magnitude"
        )
    T = A[mask] * magnitude
    w, v = np.linalg.eigh(T.transpose(0, 2, 1) @ J @ T)
    i = int(w[:, 1].argmax())
    return Peak(
        float(np.sqrt(max(0.0, w[i, 1]))),
        int(np.flatnonzero(mask)[i]),
        v[i, :, 1],
        float(w[i, 1] - w[i, 0]),
    )


def decision(predicted, reference, rim, magnitude=2000.0):
    """Score the predicted choice on the reference operator at every rim node."""
    chosen = critical(predicted, rim, magnitude)
    truth = critical(reference, rim, magnitude)
    if truth.stress == 0:
        raise ValueError("Relative decision loss needs a positive reference peak")
    realized = float(von_mises(reference[rim] @ (magnitude * chosen.direction)).max())
    return {
        "loss_pct": 100 * max(0.0, 1 - realized / truth.stress),
        "peak_error_pct": 100 * abs(chosen.stress / truth.stress - 1),
        "same_node": chosen.node == truth.node,
    }


def upper_bound(prediction, rim, tolerance, magnitude=2000.0):
    """Bound decision loss given per-column errors in the von Mises norm.

    Tolerances [N,2] refer to unit loads. The result is conditional on valid
    tolerances. No reference field enters this calculation.
    """
    choice = critical(prediction, rim, magnitude)
    e = np.asarray(tolerance, dtype=float)
    if e.shape != (len(prediction), 2) or not np.isfinite(e).all() or np.any(e < 0):
        raise ValueError("Provide two finite nonnegative column tolerances per node")
    e = magnitude * e
    p = magnitude * np.asarray(prediction)[rim]
    node_peaks = np.sqrt(np.maximum(np.linalg.eigvalsh(p.transpose(0, 2, 1) @ J @ p)[:, 1], 0))
    upper = node_peaks + np.linalg.norm(e[rim], axis=1)
    lower = max(0.0, choice.stress - e[choice.node] @ abs(choice.direction))
    if upper.max() <= 0:
        raise ValueError("The peak is identically zero")
    cap = float(np.clip(1.0 - lower / upper.max(), 0, 1))
    other = np.flatnonzero(rim) != choice.node
    certified = bool(lower > upper[other].max(initial=-np.inf))
    refined = cap
    if certified and lower > 0 and choice.gap > 0:
        h = np.linalg.norm(e[choice.node])
        rho = min(1.0, (((2 * choice.stress + h) * h) / lower) ** 2 / choice.gap)
        refined = min(cap, rho / (1 + np.sqrt(1 - rho)))
    return {"upper_pct": 100 * cap, "refined_pct": float(100 * refined), "certified": certified}
