"""Invariant geometry, asymmetric mesh messages and plane stress tensor utilities."""

import numpy as np


def frame(v, raw=False):
    if raw:
        return np.eye(2)
    t = v[3] - v[0]
    t = t / np.linalg.norm(t)
    n = np.array([t[1], -t[0]])
    n *= np.sign(n @ (v[1] - v[0]))
    return np.column_stack((n, t))


def rotate_tensor(s, q):
    """Rows of coordinates transform as x' = x @ q. Return Q^T S Q in Voigt form."""
    stress = s[..., [[0, 2], [2, 1]]]
    a = q.T @ stress @ q
    return a[..., [0, 1, 0], [0, 1, 1]]


def norm(x):
    return np.sqrt((x * x).sum(-1))
