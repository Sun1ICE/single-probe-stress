"""Reusable designs and optimal recovery for vector-valued responses.
Distances must come from a metric, possibly on repeated locations. Indices start at zero.
No restriction on the number of output components. Nonadaptive bounded-noise design.
"""

import numpy as np


def cyclic(locations, d):
    """Theorem 1. Return the zero-based coordinate of the measurement at each input site."""
    x = np.asarray(locations, float).reshape(-1)
    if d < 1 or d > len(x) or not np.isfinite(x).all():
        raise ValueError("Check input dimension and locations")
    c = np.empty(len(x), int)
    c[np.argsort(x, kind="stable")] = np.arange(len(x)) % d
    return c


def catalogue(distance, d):
    """Finite-query design. distance is an m by n array from m queries to n fixed sites."""
    a = np.asarray(distance, float)
    if (
        a.ndim != 2
        or d < 1
        or d > a.shape[1]
        or len(a) < 1
        or not np.isfinite(a).all()
        or a.min() < 0
    ):
        raise ValueError("Check query-by-site distances or input dimension")
    near = np.argsort(a, axis=1, kind="stable")[:, :d]
    rank = a[np.arange(len(a)), near[:, -1]]
    labels = np.full(a.shape[1], -1, int)
    for i in np.argsort(rank, kind="stable"):
        s = near[i]
        if np.all(labels[s] < 0):
            labels[s] = np.arange(d)
    labels[labels < 0] = np.arange((labels < 0).sum()) % d
    return labels


def nearest(distance, labels, d):
    """Nearest designs. Return a row of column-specific site indices per query and the coverage radius."""
    x = np.asarray(distance, float)
    lab = np.asarray(labels)
    if (
        x.ndim != 2
        or not x.size
        or not np.isfinite(x).all()
        or x.min() < 0
        or lab.shape != (x.shape[1],)
        or not np.array_equal(np.unique(lab), np.arange(d))
    ):
        raise ValueError("Each site needs one label and each coordinate must be represented")
    choice = np.stack(
        [np.argmin(np.where(lab[None, :] == j, x, np.inf), axis=1) for j in range(d)], axis=1
    )
    return choice, np.take_along_axis(x, choice, axis=1).max(1)


def certificate(probes, site_dist, query_dist, L, eps=0.0):
    """Theorem 5. Return column bounds and recovery weights. Cost is intended for small designs.
    Probes have shape (n,d), site distances (n,n) and one query distance vector (n,).
    For observations Y of shape (n,p), the p-by-d estimate is Y.T @ weights.T.
    """
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    U = np.asarray(probes, float)
    dist = np.asarray(site_dist, float)
    x = np.asarray(query_dist, float)
    if U.ndim != 2 or not U.size or not all(np.isfinite(z).all() for z in (U, dist, x, [L, eps])):
        raise ValueError("Inputs must be finite and probes must be a nonempty matrix")
    n, d = U.shape
    if x.shape != (n,) or dist.shape != (n, n) or L < 0 or eps < 0:
        raise ValueError("Invalid geometry or bounds")
    if (
        np.any(x < 0)
        or np.any(dist < 0)
        or not np.allclose(dist, dist.T)
        or np.any(np.diag(dist) != 0)
    ):
        raise ValueError("Expected nonnegative metric distances and zero site diagonal")
    if np.abs(U).sum(1).max() > 1 + 1.0e-10:
        raise ValueError("Each input must meet the 1-norm budget")
    if np.linalg.matrix_rank(U) < d:
        raise ValueError("Worst-column error is unbounded")
    ind = []
    col = []
    val = []
    b = []

    def bound(cols, coef, limit):
        for sign in (1, -1):
            ind.extend([len(b)] * len(cols))
            col.extend(cols)
            val.extend(np.asarray(coef) * sign)
            b.append(limit)

    for i in range(n):
        bound(i * d + np.arange(d), U[i], eps)
    for i in range(n):
        for j in range(i + 1, n + 1):
            r = x[i] if j == n else dist[i, j]
            for k in range(d):
                bound([i * d + k, j * d + k], [1.0, -1.0], L * r)
    A = coo_matrix((val, (ind, col)), shape=(len(b), (n + 1) * d)).tocsr()
    bounds = []
    w = []
    for j in range(d):
        c = np.zeros(A.shape[1])
        c[n * d + j] = -1.0
        out = linprog(c, A_ub=A, b_ub=b, bounds=(None, None), method="highs")
        if not out.success:
            raise ArithmeticError(out.message)
        dual = -out.ineqlin.marginals
        np.testing.assert_allclose(dual @ A, -c, atol=1.0e-7)
        np.testing.assert_allclose(dual @ b, -out.fun, atol=1.0e-7)
        bounds.append(-out.fun)
        w.append(dual[: 2 * n : 2] - dual[1 : 2 * n : 2])
    np.testing.assert_allclose(np.array(w) @ U, np.eye(d), atol=1.0e-7)
    return np.array(bounds), np.array(w)


def observation(operators, probes):
    """Project the final axis of each operator onto one probe at its site."""
    operators = np.asarray(operators, dtype=float)
    probes = np.asarray(probes, dtype=float)
    if operators.ndim < 2 or probes.shape != (len(operators), operators.shape[-1]):
        raise ValueError("Expected operators [n,...,d] and probes [n,d]")
    return np.einsum("i...d,id->i...", operators, probes)


def recover(weights, observed, *, prior_observed=None, prior_queries=None):
    """Apply [query, column, site] weights to measured responses or residuals.

    A prior must supply both its action at the observed probes and its
    columns at each query. The routine never needs a query reference field.
    """
    weights = np.asarray(weights, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if weights.ndim != 3 or observed.ndim < 1 or weights.shape[-1] != observed.shape[0]:
        raise ValueError("Weights and observations must refer to the same sites")
    if (prior_observed is None) != (prior_queries is None):
        raise ValueError("Supply both prior arrays for residual correction")
    if prior_observed is not None:
        if np.shape(prior_observed) != observed.shape:
            raise ValueError("Expected one prior response per observed probe")
        if np.shape(prior_queries) != (len(weights), *observed.shape[1:], weights.shape[1]):
            raise ValueError("Prior columns disagree with the requested query shape")
        observed = observed - prior_observed
    estimate = np.einsum("qdi,i...->q...d", weights, observed, optimize=True)
    return estimate if prior_queries is None else estimate + prior_queries


def line_weights(sites, labels, queries, d, method="nearest"):
    """Coordinate recovery on a line, with linear extrapolation at either end."""
    x = np.asarray(sites, dtype=float)
    q = np.asarray(queries, dtype=float)
    labels = np.asarray(labels)
    if x.ndim != 1 or q.ndim != 1 or not len(q) or not len(x):
        raise ValueError("Use nonempty vectors of sites and queries")
    distances = np.abs(q[:, None] - x)
    choice, _ = nearest(distances, labels, d)
    if method == "nearest":
        return np.eye(len(x))[choice]
    if method != "linear":
        raise ValueError("Choose nearest or linear recovery")
    weights = np.zeros((len(q), d, len(x)))
    for k in range(d):
        ids = np.flatnonzero(labels == k)
        ids = ids[np.argsort(x[ids], kind="stable")]
        pos = x[ids]
        if len(pos) < 2 or np.any(np.diff(pos) <= 0):
            raise ValueError(
                "Linear interpolation needs distinct sites and at least two per column"
            )
        j = np.clip(np.searchsorted(pos, q) - 1, 0, len(pos) - 2)
        t = (q - pos[j]) / (pos[j + 1] - pos[j])
        weights[np.arange(len(q)), k, ids[j]] = 1 - t
        weights[np.arange(len(q)), k, ids[j + 1]] = t
    return weights
