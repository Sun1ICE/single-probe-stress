"""Balanced allocation of coordinate probes before any stress labels are used."""

import random

import numpy as np
from scipy.spatial.distance import pdist

from .geometry import frame


def standardize(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not X.size or not np.isfinite(X).all():
        raise ValueError("Expected a nonempty matrix of finite descriptors")
    sd = X.std(axis=0)
    return (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def closest_pairs(z):
    """Repeatedly remove a closest pair from the remaining Euclidean sites."""
    n = len(z)
    if n < 2 or n % 2 or not np.isfinite(z).all():
        raise ValueError("Expected an even number of finite sites")
    d = pdist(z)
    order = np.argsort(d, kind="stable")
    starts = np.arange(n, dtype=np.int64)
    starts = starts * (2 * n - starts - 1) // 2
    left = np.searchsorted(starts, order, side="right") - 1
    right = left + 1 + order - starts[left]
    have = np.zeros(n, bool)
    result = []
    for i, j in zip(left, right):
        if not (have[i] or have[j]):
            result.append([i, j])
            have[i] = have[j] = True
            if len(result) * 2 == n:
                break
    assert have.all()
    return np.asarray(result)


def diameter_groups(X):
    """Find disjoint minimum-diameter quadruples in standardized descriptor space.

    Add edges in order of length. A new four-clique must contain the current
    edge and two adjacent common neighbors. Remove it as soon as it forms.
    """
    z = standardize(X)
    n = len(z)
    if n % 4:
        raise ValueError("Expected complete groups of four")
    i, j = np.triu_indices(n, 1)
    d = np.sum((z[i] - z[j]) ** 2, 1)
    rank = np.argsort(d, kind="stable")
    used = (1 << n) - 1
    neigh = [0] * n
    answer = []
    for u, v in zip(i[rank].tolist(), j[rank].tolist()):
        a = 1 << u
        b = 1 << v
        if not (a & used and b & used):
            continue
        common = neigh[u] & neigh[v] & used
        found = False
        while common:
            c = common & -common
            common ^= c
            k = c.bit_length() - 1
            rem = neigh[k] & common
            if rem:
                e = rem & -rem
                answer.append(sorted([u, v, k, e.bit_length() - 1]))
                used ^= a | b | c | e
                found = True
                break
        if not found:
            neigh[u] |= b
            neigh[v] |= a
        if used == 0:
            break
    val = np.asarray(answer)
    np.testing.assert_array_equal(np.sort(val.ravel()), np.arange(n))
    return val


def grouping(X):
    # Greedy partition. Each group is the smallest remaining four-point ball centred on a site.
    n = len(X)
    assert n % 4 == 0
    z = standardize(X)
    d = ((z[:, None] - z[None]) ** 2).sum(-1)
    # Place each center first even when two descriptors coincide.
    np.fill_diagonal(d, -1.0)
    order = np.argsort(d, axis=1, kind="stable")
    ans = []
    active = np.ones(n, bool)
    count = np.full(n, 3, int)
    for i in range(n // 4):
        ids = np.flatnonzero(active)
        # Stable tie breaking among centers and neighbors.
        while True:
            mask = np.arange(n)[None, :] <= count[ids, None]
            occupied = np.count_nonzero(active[order[ids]] & mask, axis=1)
            move = occupied < 4
            if not move.any():
                break
            count[ids[move]] += 4 - occupied[move]
            assert count.max() < n
        c = ids[d[ids, order[ids, count[ids]]].argmin()]
        ix = order[c][active[order[c]]][:4]
        assert count[c] == np.flatnonzero(order[c] == ix[-1])[0]
        active[ix] = False
        ans.append(ix)
    groups = np.array(ans)
    assert np.array_equal(np.sort(groups.ravel()), np.arange(n))
    return groups


FOUR_DESIGNS = ("runs", "random", "cycle", "group", "diameter")


def assign_four(X, L, seed, d):
    """Return one of four traction indices per plate in the supplied order."""
    if len(X) != len(L) or not len(X) or len(X) % 4:
        raise ValueError("Expected complete groups of four")
    n = len(X)
    r = np.argsort(np.argsort(L, kind="stable"), kind="stable")
    rng = np.random.default_rng([121404, seed])
    perm = rng.permutation(4)
    if d == "runs":
        v = perm[r // (n // 4)]
    elif d == "random":
        v = rng.permutation(np.tile(np.arange(4), n // 4))
    elif d == "cycle":
        v = perm[r % 4]
    elif d in ("group", "diameter"):
        v = np.zeros(n, int)
        for g in (grouping if d == "group" else diameter_groups)(X):
            v[g] = rng.permutation(4)
    else:
        raise KeyError(d)
    assert np.all(np.bincount(v) == n // 4)
    return v


def descriptor(c):
    """Nine clamp-frame coordinates for assignment across unrelated meshes."""
    v = c["vertices"]
    Q = frame(v)
    origin = (v[0] + v[3]) / 2
    X = (v - origin) @ Q
    holes = (c["xy"][c["hole"]] - origin) @ Q
    if not len(holes):
        raise ValueError("The assignment metric requires at least one hole")
    return np.r_[X[1:3].ravel(), X[3, 1], holes.mean(0), holes.std(0)]


def subset(families, count, seed):
    """Stratified sampling and fixed endpoint order for the first pass."""
    families = np.asarray(families)
    if not 0 < count <= len(families):
        raise ValueError("The training budget must lie within the available library")
    if count == len(families):
        rng = random.Random(41)
        ids = list(range(count))
        rng.shuffle(ids)
        flips = []
        for _ in ids:
            pair = [0, 1]
            rng.shuffle(pair)
            flips.append(pair[0])
        return np.array(ids), np.array(flips)
    rng = np.random.default_rng([749889, seed])
    groups, sizes = np.unique(families, return_counts=True)
    expected = count * sizes / len(families)
    quotas = expected.astype(int)
    quotas[np.argsort(quotas - expected, kind="stable")[: count - quotas.sum()]] += 1
    ids = np.concatenate(
        [
            rng.permutation(np.flatnonzero(families == g))[:k]
            for g, k in zip(groups, quotas, strict=True)
        ]
    )
    rng.shuffle(ids)
    return ids, rng.integers(0, 2, count)


def assign_two(X, lengths, seed, design):
    """Balanced normal/tangential labels for runs, random, cycle or closest pairs."""
    n = len(lengths)
    if len(X) != n or n < 2 or n % 2:
        raise ValueError("Expected an even number of plates")
    rank = np.argsort(np.argsort(lengths, kind="stable"), kind="stable")
    rng = np.random.default_rng([92023, seed])
    if design == "runs":
        return (rank >= n // 2).astype(int)
    if design == "random":
        return rng.permutation(np.repeat([0, 1], n // 2))
    if design == "cycle":
        return rank % 2
    if design == "pairs":
        pairs = closest_pairs(standardize(X))
        codes = np.empty(n, dtype=int)
        coin = rng.integers(0, 2, n // 2)
        codes[pairs[:, 0]], codes[pairs[:, 1]] = coin, 1 - coin
        return codes
    raise ValueError(f"Unknown two-mode design {design}")
