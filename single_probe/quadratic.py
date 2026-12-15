"""Affine six-node plane-stress triangles. Exact quadrature of the bilinear form.
For each original vertex average parent cell means with equal parent weights.
Point samples use the mean of incident descendant stresses evaluated at the corner.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

E = 210000.0
nu = 0.30
D = E / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])


def enrich(x, t):
    n = len(x)
    a = t.ravel()
    b = t[:, [1, 2, 0]].ravel()
    p, inv, cnt = np.unique(
        np.minimum(a, b) * n + np.maximum(a, b), return_inverse=True, return_counts=True
    )
    assert cnt.max() <= 2
    i, j = np.divmod(p, n)
    return (
        np.vstack((x, 0.5 * (x[i] + x[j]))),
        np.c_[t, n + inv.reshape(-1, 3)],
        np.column_stack([i, j]),
        cnt,
    )


def refine(x, t):
    x, h, _, _ = enrich(x, t)
    i, j, k, a, b, c = h.T
    return x, np.vstack((np.c_[i, a, c], np.c_[a, j, b], np.c_[c, b, k], np.c_[a, b, c]))


def gradient(x, t):
    X = x[t]
    a = X[:, 1] - X[:, 0]
    b = X[:, 2] - X[:, 0]
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    assert np.min(abs(det)) > 1.0e-12
    e = np.roll(X, -1, axis=1) - np.roll(X, 1, axis=1)
    return e[:, :, ::-1] * [1.0, -1.0] / det[:, None, None], np.abs(det) * 0.5


def B(g, bary):
    """Shape functions at vertices Li(2Li-1), edge midpoint functions 4LiLj."""
    if bary is not None:
        L = np.asarray(bary)[:, None]
        gv = (4.0 * L - 1.0) * g
        ge = 4.0 * (L * np.roll(g, -1, axis=1) + np.roll(L, -1, axis=0) * g)
        g = np.concatenate((gv, ge), axis=1)
    a = np.zeros((len(g), 3, 2 * g.shape[1]))
    a[:, 0, ::2] = a[:, 2, 1::2] = g[:, :, 0]
    a[:, 1, 1::2] = a[:, 2, ::2] = g[:, :, 1]
    return a


def matrices(x, t, linear=False):
    g, A = gradient(x, t)
    len(x)
    if linear:
        tbl = t
        grid = x
        R = B(g, None)
        K = R.transpose(0, 2, 1) @ (D @ R)
        _, _, boundary, counts = enrich(x, t)
    else:
        grid, tbl, boundary, counts = enrich(x, t)
        K = np.zeros((len(t), 12, 12))
        for b in ([0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5]):
            R = B(g, b)
            K += R.transpose(0, 2, 1) @ (D @ R)
        K /= 3.0
    K *= A[:, None, None]
    ij = (2 * tbl[:, :, None] + np.arange(2)).reshape(len(t), -1)
    ids = np.int32(ij)
    w = ij.shape[1]
    KK = coo_matrix(
        (K.ravel(), (ids.repeat(w, 1).ravel(), np.tile(ids, (1, w)).ravel())),
        shape=(2 * len(grid),) * 2,
    ).tocsc()
    return grid, tbl, ij, g, A, KK, boundary, counts


def markers(grid, v):
    d = np.roll(v, -1, 0) - v
    normals = d[:, ::-1] * [-1, 1] / np.linalg.norm(d, axis=1)[:, None]
    dist = abs(((grid[:, None] - v) * normals).sum(2))
    return dist[:, 3] < 1.0e-4, dist[:, 1] < 1.0e-4


def assemble(x, t, v, F, linear=False, patch=False):
    F = np.asarray(F, dtype=float).reshape(-1, 2)
    y, _T, ix, g, A, K, edges, cnt = matrices(x, t, linear)
    fixed, loaded = markers(y, v)
    b = (cnt == 1) & loaded[edges].all(1)
    j = edges[b]
    dx = np.linalg.norm(y[j[:, 1]] - y[j[:, 0]], axis=1)
    length = np.linalg.norm(v[1] - v[2])
    assert abs(dx.sum() - length) / length < 2.0e-7
    z = np.zeros(len(y))
    # Quadratic consistent line traction has weights 1:4:1.
    for i in range(2):
        np.add.at(z, j[:, i], dx / (2 if linear else 6))
    if not linear:
        z[len(x) + np.flatnonzero(b)] = dx * 2.0 / 3
    z /= dx.sum()
    assert np.all((z > 0) == loaded)
    assert np.max(abs(z @ y - (v[1] + v[2]) / 2)) < 1.0e-5
    f = (z[:, None, None] * F.T).reshape(2 * len(y), -1)
    u = np.zeros_like(f)
    if patch:
        assert not linear and len(F) == 2
        fixed = np.zeros(len(y), bool)
        fixed[edges[cnt == 1].ravel()] = True
        fixed[len(x) :] = cnt == 1
        X, Y = y.T
        U = (
            np.c_[X * Y, -0.5 * (X**2 + nu * Y**2), 0.3 * X + 0.2 * Y, -0.1 * X + 0.7 * Y]
            .reshape(-1, 2, 2)
            .transpose(0, 2, 1)
            .reshape(-1, 2)
        )
        u[np.repeat(fixed, 2)] = U[np.repeat(fixed, 2)]
        f.fill(0.0)
    free = np.flatnonzero(~np.repeat(fixed, 2))
    perm = K[free][:, free].tocsc()
    M = splu(perm, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
    u[free] = M.solve((f - K @ u)[free])
    residual = K @ u - f
    rmax = abs(residual[free]).max()
    if patch:
        q = u[ix]
        v0 = abs(u - U).max()
        c0 = 0.0
        for L in np.eye(3):
            val = D @ (B(g, L) @ q)
            expected = np.zeros_like(val)
            expected[:, 0, 0] = E * (x[t][:, :, 1] @ L)
            expected[:, :, 1] = D @ np.array([0.3, 0.7, 0.1])
            c0 = max(c0, abs(val - expected).max() / E)
        assert v0 < 1.0e-10 and c0 < 1.0e-10
        return float(v0), float(c0)
    reaction = residual.reshape(-1, 2, len(F))[fixed]
    imbalance = float(abs(reaction.sum(0) + F.T).max())
    work = f.T @ u
    moment = np.sum(y[fixed, 0, None] * reaction[:, 1] - y[fixed, 1, None] * reaction[:, 0], axis=0)
    a = 0.5 * (v[1] + v[2])
    derr = abs(moment + a[0] * F[:, 1] - a[1] * F[:, 0]).max()
    assert rmax < 3e-5 and imbalance < 3e-5 and derr < 0.08, (rmax, imbalance, derr)
    assert abs(work - work.T).max() < 1.0e-5 and np.linalg.eigvalsh(work).min() > 0
    del M, perm, K, residual
    return (
        u[ix],
        g,
        A,
        {
            "free_N": float(rmax),
            "balance_N": imbalance,
            "moment_Nmm": float(derr),
            "work": work.tolist(),
            "dofs": int(u.shape[0]),
        },
    )


def stress(x, t, v, F, level=0, linear=False):
    n = len(x)
    nt = len(t)
    T = t
    for _ in range(level):
        x, t = refine(x, t)
    U, g, A, info = assemble(x, t, v, F, linear=linear)
    # Each descendant has area A_parent/4**level. A linear stress integrates at the centroid.
    mean = D @ (B(g, None if linear else [1 / 3] * 3) @ U)
    w = 4**level
    if w > 1:
        np.testing.assert_allclose(
            A.reshape(w, nt), np.broadcast_to(A[:nt], (w, nt)), atol=1e-9, rtol=1e-9
        )
    avg = mean.reshape(w, nt, 3, -1).mean(axis=0)
    patch = np.zeros((n, 3, len(F)))
    vertex = np.zeros_like(patch)
    den = np.bincount(T.ravel(), minlength=n)
    counts = np.zeros_like(den)
    for j, L in enumerate(np.eye(3)):
        np.add.at(patch, T[:, j], avg)
        mask = t[:, j] < n
        ix = t[mask, j]
        np.add.at(counts, ix, 1)
        val = (D @ (B(g[mask], L) @ U[mask])) if not linear else mean[mask]
        np.add.at(vertex, ix, val)
    assert np.array_equal(counts, den)
    return patch / den[:, None, None], vertex / den[:, None, None], info


def check():
    # Reversed and ordinary triangles. Exact constant and linearly varying stresses.
    X = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0], [0.81, 0.65]])
    v = X[:4]
    t = np.array([[0, 1, 4], [4, 2, 1], [2, 3, 4], [4, 0, 3]], dtype=np.int64)
    err = []
    for i in range(3):
        err.append(assemble(X, t, v, np.eye(2), patch=True))
        X, t = refine(X, t)
    return err
