"""Graph diffusion experiments from Section 4 and Supplement S1."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, hadamard
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from .allocation import closest_pairs
from .recovery import nearest, observation, recover

D = 4
R = 8
alpha = 0.4
amp = 0.70
seed = 173109
L = amp * 6 * np.pi / (4 * np.sqrt(1.0 - amp**2))
SRC = [9, 14, 49, 54]
B = np.eye(R * R)[:, SRC]
edges = np.array(
    [
        (i, j)
        for i in range(R * R)
        for j in [i + 1, i + R]
        if j < R * R and (j - i == R or j % R > 0)
    ]
)
assert len(edges) == 112


def response(x, k, phase):
    """Solve the regularized graph Laplacian, preserving the source mass."""
    if np.ndim(x) == 1:
        w = 1.0 + amp * np.cos(2 * np.pi * x[:, None] * k + phase)
        sources = B
    else:
        w = 1.0 + amp * np.cos(2 * np.pi * (x @ k.T) + phase)
        sources = B[:, [0, 3]]
    A = np.broadcast_to(np.eye(R * R), (len(x), R * R, R * R)).copy()
    for j, (a, b) in enumerate(edges):
        y = alpha * w[:, j]
        A[:, a, a] += y
        A[:, b, b] += y
        A[:, a, b] -= y
        A[:, b, a] -= y
    u = np.linalg.solve(A, np.broadcast_to(sources, (len(x), *sources.shape)))
    assert np.abs(A @ u - sources).max() < 1e-11
    assert np.max(abs(u.sum(1) - 1)) < 1e-11
    return u


def grid(m):
    return (np.arange(m) + 0.5) / m


def design(n, name, j=0):
    if n < D or n % D:
        raise ValueError("The scalar budget must be a multiple of four")
    rng = np.random.default_rng([seed, j, n, 300])
    a = np.arange(n) % D
    s = grid(n)
    if name == "runs":
        a = np.sort(a)
    elif name == "random":
        a = rng.permutation(a)
    elif name == "block":
        a = np.concatenate([rng.permutation(D) for _ in range(n // D)])
    elif name == "repeat":
        s = np.repeat(grid(n // D), D)
    elif name == "all":
        s = np.repeat(grid(n), D)
        a = np.arange(n * D) % D
    elif name not in ["cyclic", "mixed", "skew"]:
        raise ValueError(name)
    q = np.eye(D)[a]
    if name == "mixed":
        q = q @ hadamard(D) / D
    if name == "skew":
        q = 0.1 * q + 0.9 * np.eye(D)[0]
    assert np.max(abs(abs(q).sum(1) - 1)) < 1e-10
    return s, q, a


def line_certificate(s, q, t, L=L, eps=0.0):
    """LP recovery on a line. Return weights, column radii and duality residual."""
    # Path inequalities generate all pairwise Lipschitz constraints on the line.
    s, q = np.asarray(s, dtype=float), np.asarray(q, dtype=float)
    if (
        q.ndim != 2
        or not q.size
        or s.shape != (len(q),)
        or L < 0
        or eps < 0
        or not all(np.isfinite(z).all() for z in (s, q, [t, L, eps]))
        or np.max(abs(q).sum(1)) > 1 + 1.0e-10
        or np.linalg.matrix_rank(q) < q.shape[1]
    ):
        raise ValueError(
            "Check dimensions, nonnegative bounds, probe rank and unit one-norm budget"
        )
    n, d = q.shape
    m = n + 1
    pts = np.r_[s, t]
    order = np.argsort(pts)
    idx = np.arange(m * d).reshape(m, d)
    right = idx[order[1:]].ravel()
    left = idx[order[:-1]].ravel()
    row_ids = np.arange(n * d)
    G = coo_matrix(
        (
            np.r_[np.ones(len(row_ids)), -np.ones(len(row_ids))],
            (np.r_[row_ids, row_ids], np.r_[right, left]),
        ),
        shape=(n * d, m * d),
    ).tocsr()
    M = coo_matrix((q.ravel(), (np.repeat(np.arange(n), d), row_ids)), shape=(n, m * d)).tocsr()
    A = vstack([G, -G, M, -M]).tocsr()
    h = L * np.repeat(np.diff(pts[order]), d)
    b = np.r_[h, h, np.full(n * 2, eps)]
    W = []
    R = []
    gap = 0.0
    for k in range(d):
        c = np.zeros(m * d)
        c[n * d + k] = 1
        opt = linprog(-c, A_ub=A, b_ub=b, bounds=(None, None), method="highs")
        if not opt.success:
            raise ArithmeticError(opt.message)
        dual = -np.asarray(opt.ineqlin.marginals)
        gap = max(
            gap,
            float(np.max(abs(A.T @ dual - c))),
            float(abs(b @ dual + opt.fun)),
            float((A @ opt.x - b).max()),
        )
        ww = dual[-2 * n : -n] - dual[-n:]
        assert np.max(abs(ww @ q - np.eye(d)[k])) < 1.0e-7 and gap < 1.0e-7
        W.append(ww)
        R.append(-opt.fun)
    return np.array(W), np.array(R), gap


def kernel_pair(queries, sites, probes, observations, length=0.1):
    """Matern-3/2 prediction with zero mean or a jointly estimated constant trend."""
    if not np.isfinite(length) or length <= 0:
        raise ValueError("The kernel length must be positive")

    def covariance(a, b):
        z = np.sqrt(3.0) * cdist(a, b) / length
        return (1 + z) * np.exp(-z)

    K = covariance(sites, sites) * (probes @ probes.T)
    fac = cho_factor(K + 1.0e-6 * np.eye(len(sites)))
    cross = covariance(queries, sites)
    dual = cho_solve(fac, observations)
    W = cho_solve(fac, probes)
    mean = np.linalg.solve(probes.T @ W, probes.T @ dual)

    def apply(coeff):
        return np.einsum("qi,iv,id->qvd", cross, coeff, probes, optimize=True)

    return apply(dual), apply(dual - W @ mean) + mean.T


def scalar_family(trial):
    rng = np.random.default_rng([seed, trial, 180])
    return rng.integers(1, 4, len(edges)), rng.uniform(0, 2 * np.pi, len(edges))


def experiments(p, trial, budget):
    """Yield a common reference and one set of observations per design."""
    if p == 1:
        k, phase = scalar_family(trial)
        x = grid(512)
        reference = response(x, k, phase)
        pool = response(grid(budget), k, phase)
        for name in ("cyclic", "random", "block", "runs", "repeat", "mixed", "skew", "all"):
            s, U, labels = design(budget, name, trial)
            if name == "repeat":
                operators = np.repeat(response(grid(budget // 4), k, phase), 4, axis=0)
            else:
                operators = np.repeat(pool, 4, axis=0) if name == "all" else pool
            yield name, x[:, None], reference, s[:, None], U, observation(operators, U)
        return

    rng = np.random.default_rng([229701, p, trial])
    v = rng.normal(size=(len(edges), p))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    k = v * rng.integers(1, 4, (len(edges), 1))
    phase = rng.uniform(0, 2 * np.pi, len(edges))
    x, s = rng.uniform(size=(512, p)), rng.uniform(size=(budget, p))
    reference, pool = response(x, k, phase), response(s, k, phase)
    idx, order = np.arange(budget), np.argsort(s[:, 0])
    half = budget // 2
    pairs = closest_pairs(s)
    labels = np.zeros(budget, dtype=int)
    labels[pairs[np.arange(half), rng.integers(0, 2, half)]] = 1
    # The site rows are already in a random order, independent of their coordinates.
    plans = {
        "runs": (order[:half], order[half:]),
        "cyclic": (order[::2], order[1::2]),
        "random": (idx[::2], idx[1::2]),
        "pairs": (idx[labels == 0], idx[labels == 1]),
        "repeat": (idx[:half], idx[:half]),
        "all": (idx, idx),
    }
    for name, (ia, ib) in plans.items():
        U = np.repeat(np.eye(2), len(ia), axis=0)
        samples = np.concatenate((pool[ia, :, 0], pool[ib, :, 1]))
        yield name, x, reference, s[np.r_[ia, ib]], U, samples


def trial_scores(p, trial, budget, length=0.1):
    for name, x, T, s, U, Y in experiments(p, trial, budget):
        d = U.shape[1]
        record = {
            "dim": p,
            "trial": trial,
            "budget": budget,
            "observations": len(U),
            "design": name,
        }
        if name not in ("mixed", "skew"):
            distance = cdist(x, s)
            choices, radius = nearest(distance, U.argmax(1), d)
            pred = Y[choices].transpose(0, 2, 1)
            chosen = np.take_along_axis(distance, choices, axis=1)
            if np.any(np.linalg.norm(pred - T, axis=1) > L * chosen + 1e-9):
                raise ArithmeticError("The analytic Lipschitz bound failed")
            r = np.partition(distance, d - 1, axis=1)[:, d - 1]
            if p == 1 and name == "cyclic":
                np.testing.assert_allclose(radius, r)
            if name == "pairs" and np.any(radius > 3 * r + 1e-10):
                raise ArithmeticError("Closest-pair coverage exceeds the bound")
            record["nearest"] = 100 * np.linalg.norm(pred - T) / np.linalg.norm(T)
        K, H = kernel_pair(x, s, U, Y, length)
        record["kernel"] = 100 * np.linalg.norm(K - T) / np.linalg.norm(T)
        record["trend"] = 100 * np.linalg.norm(H - T) / np.linalg.norm(T)
        yield record


def certificate_scores():
    """Replicate the noise and probe controls on the first scalar family."""
    k, phase = scalar_family(0)
    x = grid(64)
    T = response(x, k, phase)
    for name in ("cyclic", "random", "block", "runs", "repeat", "mixed", "skew"):
        s, U, _ = design(32, name)
        Y = observation(response(s, k, phase), U)
        rng = np.random.default_rng([seed, 941])
        noise = rng.normal(size=Y.shape)
        noise /= np.linalg.norm(noise, axis=1, keepdims=True)
        for eps in (0.0, 0.002):
            rows = [line_certificate(s, U, t, eps=eps) for t in x]
            W, bounds, gaps = map(np.array, zip(*rows))
            estimate = recover(W, Y + eps * noise)
            errors = np.linalg.norm(estimate - T, axis=1)
            lower = L * np.partition(abs(x[:, None] - s), 3, axis=1)[:, 3] + eps
            if (errors > bounds + 1.0e-7).any() or (bounds.max(1) < lower - 1.0e-7).any():
                raise ArithmeticError("Invalid recovery certificate")
            if name == "cyclic":
                np.testing.assert_allclose(bounds.max(1), lower, atol=1.0e-7)
            yield {
                "design": name,
                "noise": eps,
                "radius": bounds.max(1).mean(),
                "error": errors.max(1).mean(),
                "max_gap": gaps.max(),
            }


def summary(p=1, trials=20, budget=None, length=0.1):
    """Mean of within-family relative Frobenius errors, in percent."""
    budget = (64 if p == 1 else 256) if budget is None else budget
    if p not in (1, 2, 4) or trials < 1 or budget < 4 or budget % 2:
        raise ValueError("Check dimension, number of trials and even budget")
    with threadpool_limits(limits=1):
        rows = [r for j in range(trials) for r in trial_scores(p, j, budget, length)]
    means = {}
    for name in dict.fromkeys(r["design"] for r in rows):
        group = [r for r in rows if r["design"] == name]
        means[name] = {
            key: float(np.mean([r[key] for r in group]))
            for key in ("nearest", "kernel", "trend")
            if key in group[0]
        }
    return rows, means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--budget", type=int, help="Defaults to 64 in 1D or 256 in 2D and 4D")
    parser.add_argument("--length", type=float, default=0.1)
    parser.add_argument("--certificates", action="store_true", help="Run the 32-site LP experiment")
    parser.add_argument("--csv", type=Path, help="New output file with trial-level scores")
    args = parser.parse_args()
    if args.certificates:
        with threadpool_limits(limits=1):
            rows = list(certificate_scores())
        print("Design       Noise    Radius     Error    Max LP gap")
        for r in rows:
            print(
                "{design:10s} {noise:7.3f} {radius:9.3f} {error:9.3f} {max_gap:13.1e}".format(**r)
            )
    else:
        rows, means = summary(args.dim, args.trials, args.budget, args.length)
        print(f"Mean relative errors (%) over {args.trials} families, {args.dim}D contexts")
        print("Design      Probes   Nearest    Kernel     Trend")
        for design_name, r in means.items():
            n = next(x["observations"] for x in rows if x["design"] == design_name)
            near = f"{r['nearest']:.2f}" if "nearest" in r else "-"
            print(f"{design_name:10s} {n:7d} {near:>9s} {r['kernel']:9.2f} {r['trend']:9.2f}")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
