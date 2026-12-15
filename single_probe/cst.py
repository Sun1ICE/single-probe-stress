"""Constant-strain triangle plane stress. Rows of force are physical resultants."""

from time import perf_counter as clock

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def solve(c, F):
    """Return global nodal stresses [N,3,K], timings (ms) and equilibrium errors (N)."""
    t0 = clock()
    xy, tri, vertices = c["xy"], c["tri"], c["vertices"]
    F = np.asarray(F, dtype=float).reshape(-1, 2)
    n = len(xy)
    v = vertices
    d = np.roll(v, -1, 0) - v
    normals = d[:, ::-1] * [-1, 1] / np.linalg.norm(d, axis=1)[:, None]
    dist = np.abs(((xy[:, None] - v) * normals).sum(2))
    fixed, loaded = dist[:, 3] < 1.0e-4, dist[:, 1] < 1.0e-4
    np.testing.assert_array_equal(loaded, c["loaded"])
    np.testing.assert_array_equal(fixed, c["fixed"])
    f = np.zeros((n, 2, len(F)))
    f[loaded] = F.T / loaded.sum()
    co = xy[tri]
    a, b = co[:, 1] - co[:, 0], co[:, 2] - co[:, 0]
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    assert np.min(np.abs(det)) > 1.0e-10
    t = (np.roll(co, -1, axis=1) - np.roll(co, 1, axis=1)) / det[:, None, None]
    B = np.zeros((len(tri), 3, 6))
    B[:, 0, ::2] = B[:, 2, 1::2] = t[:, :, 1]
    B[:, 1, 1::2] = B[:, 2, ::2] = -t[:, :, 0]
    S = (210000.0 / 0.91 * np.array([[1.0, 0.3, 0], [0.3, 1.0, 0], [0, 0, 0.35]])) @ B
    k = (B.transpose(0, 2, 1) @ S) * (0.5 * np.abs(det))[:, None, None]
    ix = (tri[:, :, None] * 2 + np.arange(2)).reshape(-1, 6)
    K = coo_matrix(
        (k.ravel(), (ix.repeat(6, 1).ravel(), np.tile(ix, (1, 6)).ravel())), shape=(2 * n, 2 * n)
    ).tocsc()
    free = np.flatnonzero(np.repeat(~fixed, 2))
    u = np.zeros((2 * n, len(F)))
    Kfree = K[free][:, free]
    t1 = clock()
    lu = splu(Kfree)
    t2 = clock()
    u[free] = lu.solve(f.reshape(-1, len(F))[free])
    t3 = clock()
    elem = np.einsum("eij,ejk->eik", S, u[ix])
    y = np.zeros((n, 3, len(F)))
    for i in range(3):
        np.add.at(y, tri[:, i], elem)
    y /= np.bincount(tri.ravel())[:, None, None]
    t4 = clock()
    residual = (K @ u).reshape(n, 2, len(F)) - f
    bal = residual[fixed].sum(0) + F.T
    assert (
        np.isfinite(y).all()
        and np.max(abs(residual[~fixed])) < 1.0e-6
        and np.max(abs(bal)) < 1.0e-6
    )
    return (
        y,
        np.array([t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0]) * 1.0e3,
        np.array([abs(bal).max(), abs(residual[~fixed]).max()]),
    )
