"""Geometry-only input for conforming TRIA3 plates with any number of holes."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _real(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"Expected finite real values in {name}")
    return a.astype(float, copy=False)


def _topology(x, t):
    n = len(x)
    a, b, c = x[t].transpose(1, 0, 2)
    signed = _cross(b - a, c - a)
    if np.any(np.abs(signed) <= 1e-14 * np.ptp(x, axis=0).max() ** 2):
        raise ValueError("Degenerate triangle")

    # Orient just the half edges. Winding in the user's element table is arbitrary.
    p = t.ravel()
    q = t[:, [1, 2, 0]].ravel()
    ccw = np.repeat(signed > 0, 3)
    u, v = np.where(ccw, p, q), np.where(ccw, q, p)
    key = np.minimum(u, v) * n + np.maximum(u, v)
    ids, first, inv, counts = np.unique(
        key, return_index=True, return_inverse=True, return_counts=True
    )
    edges = np.column_stack(np.divmod(ids, n))
    # Every interior edge must bound a triangle on each side, even after reflection.
    if counts.max() > 2 or np.any(np.bincount(inv, u < v)[counts == 2] != 1):
        raise ValueError("Non-manifold edge, duplicate element or overlapping triangles")
    graph = csr_matrix((np.ones(len(edges)), edges.T), shape=(n, n))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Require a single connected plate")
    k = first[counts == 1]
    a, b = u[k], v[k]
    degree = np.bincount(a, minlength=n)
    if degree.max() > 1 or not np.array_equal(degree, np.bincount(b, minlength=n)):
        raise ValueError("Boundary loops must be disjoint closed curves")
    return edges, counts, a, b


def _check_crossings(x, a, b):
    """Reject crossings/touches between non-incident boundary segments."""
    p, q = x[a], x[b]
    lo, hi = np.minimum(p, q), np.maximum(p, q)
    # Bounding boxes prune exact orientation tests. Block to bound temporary memory.
    idx = np.arange(len(a))
    for start in range(0, len(idx), 256):
        block = idx[start : start + 256, None]
        i, j = np.nonzero(
            (block < idx)
            & (a[block] != b)
            & (b[block] != a)
            & (lo[block, 0] <= hi[:, 0])
            & (hi[block, 0] >= lo[:, 0])
            & (lo[block, 1] <= hi[:, 1])
            & (hi[block, 1] >= lo[:, 1])
        )
        if len(i):
            i += start
            d = q - p
            s = _cross(d[i], p[j] - p[i]) * _cross(d[i], q[j] - p[i])
            t = _cross(d[j], p[i] - p[j]) * _cross(d[j], q[i] - p[j])
            if np.any((s <= 0) & (t <= 0)):
                raise ValueError("Intersecting boundary edges")


def _boundaries(x, vertices, a, b, tol):
    delta = np.roll(vertices, -1, 0) - vertices
    length = np.linalg.norm(delta, axis=1)
    if np.any(length <= tol):
        raise ValueError("Repeated vertices")
    normal = delta[:, [1, 0]] * [-1, 1] / length[:, None]
    turns = (np.roll(delta, -1, 0) * normal).sum(1)
    if not (np.all(turns > tol) or np.all(turns < -tol)):
        raise ValueError("Expected four strictly convex vertices in boundary order")
    normal *= np.sign(turns[0])
    diff = x[:, None] - vertices
    dist = (diff * normal).sum(2)
    if dist.min() < -tol:
        raise ValueError("Node outside the specified plate")
    matches = np.einsum("ijk,ijk->ij", diff, diff) <= tol**2
    if not np.all(matches.sum(0) == 1) or matches.any(1).sum() != 4:
        raise ValueError("Each vertex must match one distinct mesh node")
    corner = matches.any(1)
    on_side = dist <= tol
    if np.any(on_side.sum(1) > 1 + corner.astype(int)):
        raise ValueError("Ambiguous side classification near a vertex")
    boundary = np.zeros(len(x), bool)
    boundary[a] = True
    outside = on_side.any(1)
    if np.any(outside & ~boundary):
        raise ValueError("Interior node on the outer boundary")
    common = (on_side[a] & on_side[b]).any(1)
    if not np.array_equal(common, outside[a] | outside[b]):
        raise ValueError("Outer boundary must follow all four specified sides")
    _check_crossings(x, a, b)

    # On a CCW element the material lies to the left of every half edge.
    # Therefore all the inner rings are clockwise here. Reverse only these.
    successor = dict(zip(a.tolist(), b.tolist()))
    n_outer = 0
    loops = []
    while successor:
        j = next(iter(successor))
        ring = []
        while j in successor:
            ring.append(j)
            j = successor.pop(j)
        nodes = np.asarray(ring, dtype=np.int64)
        rel = x[nodes] - x[nodes[0]]
        signed = _cross(rel[:-1], rel[1:]).sum()
        if outside[j]:
            if signed <= 0 or corner[nodes].sum() != 4:
                raise ValueError("Invalid outer loop")
            n_outer += 1
        else:
            if signed >= 0:
                raise ValueError("Invalid hole loop")
            loops.append(nodes[::-1].copy())
    if n_outer != 1:
        raise ValueError("Expected one quadrilateral outer boundary")
    return on_side[:, 3], on_side[:, 1], corner, boundary & ~outside, loops


def from_mesh(xy, tri, vertices, force=None, tol=1e-4):
    """Return graph geometry, boundary masks and the inner polygonal loops.

    Supply xy[N,2] in mm, tri[M,3] with zero-based indices, and vertices[4,2]
    in either winding. P1-P4 is clamped and P2-P3 receives the resultant force
    in N, equally distributed over its nodes. tol is the matching tolerance in mm.
    loops is a list of CCW node-index arrays in global XY, without repeated end
    points. Neither list order nor the first vertex carries physical meaning.
    """
    x = _real(xy, "xy")
    v = _real(vertices, "vertices")
    f = _real([0.0, 0.0] if force is None else force, "force")
    tol = _real(tol, "tol")
    if tol.ndim or tol <= 0:
        raise ValueError("tol must be a positive scalar")
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 4 or v.shape != (4, 2) or f.shape != (2,):
        raise ValueError("Expected xy[N,2], vertices[4,2] and force[2]")
    ordered = x[np.lexsort(x.T)]
    if np.any(np.all(ordered[1:] == ordered[:-1], axis=1)):
        raise ValueError("Duplicate node coordinates")
    t = np.asarray(tri)
    if (
        t.ndim != 2
        or t.shape[1] != 3
        or t.dtype.kind not in "iu"
        or not t.size
        or t.min() < 0
        or t.max() >= len(x)
    ):
        raise ValueError("Expected a nonempty zero-based integer TRIA3 table")
    t = t.astype(np.int64, copy=False)
    if not np.all(np.bincount(t.ravel(), minlength=len(x))):
        raise ValueError("Unused mesh nodes")
    edges, counts, a, b = _topology(x, t)
    fixed, loaded, corner, hole, loops = _boundaries(x, v, a, b, float(tol))
    if len(x) - len(edges) + len(t) != 1 - len(loops):
        raise ValueError("Euler characteristic does not match the boundary loops")
    return {
        "xy": x,
        "tri": t,
        "vertices": v,
        "force": f,
        "fixed": fixed,
        "loaded": loaded,
        "corner": corner,
        "hole": hole,
        "loops": loops,
        "edges": edges,
        "counts": counts,
    }
