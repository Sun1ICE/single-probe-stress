"""Exact assignment probabilities on a line, with an independent enumeration check."""

import itertools
import math
from math import comb

import numpy as np


def design(n, d, law):
    """Return first-hit probabilities, radius ratios and probability of complete coverage by rank d."""
    if n < 1 or d < 1 or n % d:
        raise ValueError("Use a positive number of complete groups")
    x = (np.arange(n) + 0.5) / n
    t = (np.arange(n * 4) + 0.5) / (4 * n)
    distance = np.abs(t[:, None] - x[None, :])
    order = np.argsort(distance, axis=1)
    near = np.sort(distance, axis=1)
    assert np.all(np.diff(near, axis=1) > 0)
    m = n // d
    assert d * m == n
    # A particular channel has the same distribution as each other channel by symmetry.
    p = np.zeros_like(near)
    cdf = np.zeros_like(near)
    for i, rank in enumerate(order):
        if law in ["cycle", "runs"]:
            code = (np.arange(n) % d if law == "cycle" else np.arange(n) // m)[rank]
            intact = np.zeros(d, dtype=bool)
            for k, j in enumerate(code):
                p[i, k] = float(not intact[j]) / d
                intact[j] = True
                cdf[i, k] = float(intact.all())
        elif law in ["balanced", "block"]:
            for k in range(1, n + 1):
                counts = np.bincount(rank[:k] // d, minlength=m)

                def no_color(a, k=k, counts=counts):
                    if law == "balanced":
                        return comb(n - a * m, k) / comb(n, k)
                    return math.prod(comb(d - a, int(j)) / comb(d, int(j)) for j in counts)

                # Probability a fixed mode has been observed in the k closest sites.
                p[i, k - 1] = 1.0 - no_color(1)
                cdf[i, k - 1] = sum((-1) ** a * comb(d, a) * no_color(a) for a in range(d + 1))
            p[i] = np.diff(p[i], prepend=0.0)
        else:
            raise ValueError(law)
    pc = np.diff(cdf, axis=1, prepend=0.0)
    assert p.min() > -1e-12 and pc.min() > -1e-12
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-10)
    np.testing.assert_allclose(pc.sum(1), 1.0, atol=1e-10)
    # All modes can first occur together at rank d.
    np.testing.assert_allclose(pc[:, : d - 1], 0.0, atol=1e-10)
    w = np.take_along_axis(p, order.argsort(axis=1), axis=1)
    ratio = np.sum(near * pc, axis=1) / near[:, d - 1]
    if law == "cycle":
        np.testing.assert_allclose(ratio, 1.0)
    return w, ratio, pc[:, d - 1], order, near


def check(n=8):
    mx = 0.0
    for d in (2, 4):
        for law in ("cycle", "runs", "block", "balanced"):
            w, r, c, order, near = design(n, d, law)
            if law == "block":
                ids = [
                    sum(x, ())
                    for x in itertools.product(itertools.permutations(range(d)), repeat=n // d)
                ]
            elif law == "balanced":
                ids = sorted(set(itertools.permutations(list(range(d)) * (n // d))))
            else:
                C = np.arange(n) % d if law == "cycle" else np.arange(n) // (n // d)
                ids = [np.array(p)[C] for p in itertools.permutations(range(d))]
            B = np.array(ids)
            A = B[:, order]
            rank = np.max(np.stack([np.argmax(A == k, axis=2) for k in range(d)], axis=-1), axis=-1)
            f = (near[np.arange(len(order)), rank] / near[:, d - 1]).mean(0)
            h = (rank == d - 1).mean(0)
            first = order[np.arange(len(order)), (A == 0).argmax(2)]
            q = np.eye(n)[first].mean(0)
            mx = max(mx, np.max(abs(r - f)), np.max(abs(h - c)), np.max(abs(w - q)))
    assert mx < 1.0e-10
    return mx
