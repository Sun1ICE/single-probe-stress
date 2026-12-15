"""Uniform and linearly varying tractions in the clamp frame."""

import numpy as np
from scipy.sparse.linalg import splu

from . import quadratic as fe
from .geometry import frame, rotate_tensor


def loads(x, v, corners):
    q = frame(v)
    d = v[2] - v[1]
    L = np.linalg.norm(d)
    ss = (x - v[1]) @ d / (L * L)
    phi = np.c_[np.ones(len(ss)), np.sqrt(3) * (2 * ss - 1)]
    w = np.zeros((len(x), 2))
    dx = np.linalg.norm(x[corners[:, 0]] - x[corners[:, 1]], axis=1)
    for j in [0, 1]:
        np.add.at(
            w, corners[:, j], dx[:, None] * (2 * phi[corners[:, j]] + phi[corners[:, 1 - j]]) / 6.0
        )
    f = (w[:, None, :, None] * q[None, :, None, :] * 14.0).reshape(-1, 2, 4)
    np.testing.assert_allclose(phi.T @ w, np.eye(2) * L, rtol=2e-8, atol=1e-6)
    np.testing.assert_allclose(f.sum(0), np.pad(14 * L * q, ((0, 0), (0, 2))), atol=1e-5)
    return f


def linear_modes(c, check=False):
    """Return local 14 N/mm responses, global 2 kN axes and equilibrium checks."""
    x, t, v = c["xy"], c["tri"], c["vertices"]
    q = frame(v)
    L = np.linalg.norm(v[2] - v[1])
    y, _, ix, g, _A, K, edges, cnt = fe.matrices(x, t, True)
    fixed, loaded = fe.markers(y, v)
    assert np.array_equal(fixed, c["fixed"]) and np.array_equal(loaded, c["loaded"])
    corners = edges[(cnt == 1) & loaded[edges].all(1)]
    f = loads(x, v, corners)
    if check:
        rev = loads(x, v[::-1], corners)
        np.testing.assert_allclose(f * [1, -1, -1, 1], rev, atol=1.0e-8)
    free = np.flatnonzero(np.repeat(~fixed, 2))
    S = fe.splu(K[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
    force = f.reshape(-1, 4)
    u = np.zeros_like(force)
    u[free] = S.solve(force[free])
    R = (K @ u - force).reshape(len(x), 2, 4)
    balance = np.max(abs(R[fixed].sum(0) + f.sum(0)))
    mass = f.copy()
    mass[fixed] += R[fixed]
    mom = np.max(abs((x[:, 0, None] * mass[:, 1] - x[:, 1, None] * mass[:, 0]).sum(0)))
    assert np.linalg.eigvalsh(u.T @ force).min() > 0.0
    free_error = np.max(abs(R[~fixed]))
    assert free_error < 1e-5 and balance < 1e-5 and mom < 1e-3
    raw = fe.D @ (fe.B(g, None) @ u[ix])
    nod = np.zeros((len(x), 3, 4))
    for i in range(3):
        np.add.at(nod, t[:, i], raw)
    nod /= np.bincount(t.ravel())[:, None, None]
    lin = 0.0
    if check:
        U = np.array([1.0, -1.0, 1.0, 1.0]) / 4.0
        u0 = S.solve(force[free] @ U)
        lin = np.linalg.norm(u0 - u[free] @ U) / np.linalg.norm(u0)
        assert lin < 1.0e-10
    globalF = nod[:, :, :2] @ q.T * (2000.0 / (14 * L))
    local = np.stack([rotate_tensor(nod[:, :, i], q) for i in range(4)], axis=2)
    return local, globalF, [free_error, balance, mom, lin]


def patch_modes(x, t, v, check=False, level=2):
    """Return flattened local 14 N/mm patch columns and equilibrium checks."""
    if level not in (0, 1, 2, 3):
        raise ValueError("Choose a refinement level from 0 to 3")
    Q = frame(v)
    n = len(x)
    nt = len(t)
    P = t
    for _ in range(level):
        x, t = fe.refine(x, t)
    y, local, ix, g, A, K, edges, cnt = fe.matrices(x, t)
    fixed, bnd = fe.markers(y, v)
    busy = (cnt == 1) & bnd[edges].all(1)
    ed = edges[busy]
    z = np.zeros(len(y))
    d = np.linalg.norm(y[ed[:, 1]] - y[ed[:, 0]], axis=1)
    # The product of quadratic shape and linear traction is cubic. Simpson is exact.
    for k in (0, 1):
        np.add.at(z, ed[:, k], d / 6.0)
    z[len(x) + np.flatnonzero(busy)] = 2.0 * d / 3.0
    delta = v[2] - v[1]
    L = np.linalg.norm(delta)
    s = (y - v[1]) @ delta / L**2
    assert np.max(abs(z.sum() - L)) < 1.0e-7 and np.array_equal(z > 0, bnd)
    phi = np.stack([np.ones(len(y)), np.sqrt(3.0) * (2.0 * s - 1.0)], axis=1)
    np.testing.assert_allclose(phi.T @ (phi * z[:, None]), np.eye(2) * L, rtol=1.0e-8, atol=1.0e-7)
    nod = (14.0 * z[:, None, None, None] * Q[None, :, None, :] * phi[:, None, :, None]).reshape(
        len(y), 2, 4
    )
    # Applied-mode vector resultants, first moments and cross-products evaluated independently.
    res = nod.sum(0)
    mom = np.einsum("ij,ilk->jlk", y, nod)
    np.testing.assert_allclose(
        res, np.pad(Q * 14.0 * L, ((0, 0), (0, 2))), rtol=1.0e-8, atol=1.0e-6
    )
    for k, a in enumerate([(v[1] + v[2]) / 2.0, delta / np.sqrt(12.0)]):
        np.testing.assert_allclose(
            mom[:, :, 2 * k : 2 * k + 2], 14.0 * L * a[:, None, None] * Q, rtol=1.0e-8, atol=0.0002
        )
    f = nod.reshape(-1, 4)
    free = np.flatnonzero(~np.repeat(fixed, 2))
    p = splu(K[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
    u = np.zeros_like(f)
    u[free] = p.solve(f[free])
    w = f.T @ u
    assert np.linalg.eigvalsh(w).min() > 0.0 and np.max(abs(w.T - w)) < 1.0e-6
    e = K @ u - f
    r = np.max(abs(e[free]))
    reaction = e.reshape(-1, 2, 4)[fixed]
    balance = np.max(abs(res + reaction.sum(0)))
    total = nod.copy()
    total[fixed] += reaction
    m = np.max(abs((y[:, 0, None] * total[:, 1] - y[:, 1, None] * total[:, 0]).sum(0)))
    assert r < 1.0e-5 and balance < 1.0e-5 and m < 0.04, (r, balance, m)
    lin = 0.0
    if check:
        q = np.array([1.0, -2.0, 3.0, -4.0]) / 10.0
        direct = p.solve(f[free] @ q)
        lin = np.linalg.norm(direct - u[free] @ q) / np.linalg.norm(direct)
        assert lin < 1.0e-10
    del K, p
    mean = fe.D @ (fe.B(g, [1 / 3] * 3) @ u[ix])
    assert np.max(np.ptp(A.reshape(4**level, nt), axis=0)) < 1.0e-8
    avg = mean.reshape(4**level, nt, 3, 4).mean(0)
    value = np.zeros((n, 3, 4))
    for j in range(3):
        np.add.at(value, P[:, j], avg)
    value /= np.bincount(P.ravel(), minlength=n)[:, None, None]
    local = np.stack([rotate_tensor(a, Q) for a in np.moveaxis(value, -1, 0)], axis=-1)
    return local.reshape(-1, 4), np.array([r, balance, m, lin])
