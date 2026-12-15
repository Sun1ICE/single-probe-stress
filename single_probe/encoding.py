"""Fixed-width local and nonlocal features of the actual polygonal voids.

All coordinates live in the clamped-edge frame. No force, material response,
hole parameters, family id or graph id are used by encode().
"""

import numpy as np

from .geometry import frame, norm

VERSION = "contours-v1"


def z2(x):
    return x[..., 0] + 1j * x[..., 1]


def real_columns(*channels):
    return np.column_stack([r for c in channels for r in (c.real, c.imag)])


def contour_fields(x, loops):
    """Angular moments integrated over all panels and pooled area moments.

    Fields depend only on the polygon, not on the index of the first point,
    the winding of a ring, or the ordering of different rings.
    """
    z = z2(x)
    m = len(z)
    on = np.zeros((m, 7))
    pooled = np.zeros((m, 13))
    heads, tails = [], []
    for ring in loops:
        p = z[ring]
        rel = p - p.mean()
        cross = (rel.conj() * np.roll(rel, -1)).imag
        if cross.sum() < 0:
            ring, p = ring[::-1], p[::-1]
            rel = p - p.mean()
            cross = (rel.conj() * np.roll(rel, -1)).imag
        area = cross.sum() / 2
        mid = p.mean() + (cross * (rel + np.roll(rel, -1))).sum() / (6 * area)
        end = np.roll(p, -1)
        heads.append(p)
        tails.append(end)
        seg = end - p
        normal = -1j * seg / abs(seg)
        prev = np.roll(normal, 1)
        turn = np.angle(normal * prev.conj())
        bisect = (normal + prev) / np.maximum(abs(normal + prev), 1.0e-12)
        on[ring] = np.column_stack((turn, real_columns(bisect, bisect**2, bisect**4)))
        # Smooth far-field terms of each void. No division by distance to a
        # centroid (a concave boundary may go right through that point).
        r = z - mid
        a2 = area / np.pi
        den = abs(r) ** 2 + 0.25 * a2
        w = a2 / den
        direction = r / np.sqrt(den)
        d2 = direction**2
        pooled += np.column_stack(
            (
                w,
                w * w,
                w**3,
                real_columns(
                    w * direction, w * d2, w * d2 * direction, w * d2 * d2, w * w * d2 * d2
                ),
            )
        )
    # Midpoint quadrature. Each term carries panel length, not a node count.
    # Smooth kernels avoid nearest-hole changes on a medial axis.
    a = np.concatenate(heads) if heads else np.empty(0, complex)
    b = np.concatenate(tails) if tails else np.empty(0, complex)
    size, normals = abs(b - a), -1j * (b - a) / abs(b - a)
    centers = (a + b) * 0.5
    field = np.zeros((m, 27))
    # Bounded temporary storage on larger meshes.
    stride = max(1, 160000 // max(1, len(a)))
    for k in range(0, m, stride):
        r = z[k : k + stride, None] - centers
        d2 = r.real**2 + r.imag**2
        along = (r * normals.conj()).real
        along = np.minimum(np.maximum(along**2, 0), d2)
        off = np.maximum(d2 - along, 0)
        gap = np.sqrt(along + np.maximum(np.sqrt(off) - 0.5 * size, 0) ** 2)
        gap = gap.min(axis=1, initial=np.inf)
        fields = [np.exp(-gap / 8), 15 / (15 + gap)]
        for s in (6.0, 20.0):
            inv = 1 / (s * s + d2)
            weight = size * (s**3 / np.pi) * inv**2
            flux = (r * normals.conj()).real * size * inv / np.pi
            u = r * np.sqrt(inv)
            fields.extend(
                (
                    weight.sum(1),
                    flux.sum(1),
                    real_columns(
                        weight @ normals,
                        weight @ (normals**2),
                        weight @ (normals**4),
                        (flux * u**2).sum(1),
                        (flux * u**4).sum(1),
                    ),
                )
            )
        fields.append((size * np.exp(-d2 / (2 * 40**2))).sum(1) / 100)
        field[k : k + stride] = np.column_stack(fields)
    return np.column_stack([on, pooled, field])


def stencil(c, x):
    """Directed TRIA3 edges with incident facet geometry in the same frame."""
    edges, cnt, tri = c["edges"], c["counts"], c["tri"]
    n = len(x)
    src, dst = np.vstack((edges, edges[:, ::-1])).T
    vec = x[src] - x[dst]
    length = norm(vec)
    u, v = (vec / length[:, None]).T
    deg = np.bincount(dst)
    ns = len(edges)
    # Incident apex relative to midpoint, in edge-length units. Average
    # separately over triangles, retaining a signed shape descriptor.
    a, b, p = tri.ravel(), tri[:, [1, 2, 0]].ravel(), tri[:, [2, 0, 1]].ravel()
    keys = edges[:, 0] * n + edges[:, 1]
    ix = np.searchsorted(keys, np.minimum(a, b) * n + np.maximum(a, b))
    delta = x[p] - (x[a] + x[b]) * 0.5
    height = abs(delta[:, 0] * v[ix] - delta[:, 1] * u[ix])
    cot = ((x[p] - x[a]) * (x[p] - x[b])).sum(1) / (height * length[ix])
    shape = np.column_stack([delta / length[ix, None], height / length[ix], cot])
    avg = np.zeros((ns, 4))
    np.add.at(avg, ix, shape)
    avg = np.tile(avg / cnt[:, None], (2, 1))
    edge = np.column_stack(
        [
            np.ones(len(src)),
            u,
            v,
            u * u - v * v,
            2 * u * v,
            (length - 10) / 3,
            np.tile(2 - cnt, 2),
            10 / length - 1,
            avg,
            c["hole"][src],
            c["hole"][dst],
            (u * u - v * v) * avg[:, 3],
            2 * u * v * avg[:, 3],
        ]
    )
    local = np.zeros((n, edge.shape[1]))
    np.add.at(local, dst, edge / deg[dst, None])
    return src, dst, edge, 1 / deg[dst, None], np.c_[deg / 6, local[:, 1:12]]


def encode(c, flipped=False, kind="contour"):
    vert = c["vertices"][::-1] if flipped else c["vertices"]
    q = frame(vert)
    o = 0.5 * (vert[0] + vert[3])
    x, v = (c["xy"] - o) @ q, (vert - o) @ q
    d = np.roll(v, -1, 0) - v
    length = norm(d)
    tangent = d / length[:, None]
    normal = tangent[:, ::-1] * [-1, 1]
    normal *= np.sign(((v.mean(0) - v) * normal).sum(1, keepdims=True))
    w = x[:, None] - v
    h = (w * normal).sum(2).clip(min=0)
    r = norm(w)
    span = (h[:, 0] + h[:, 2]).clip(min=1.0)
    lever = (v[1] + v[2]) / 2 - x
    bend = (h[:, 0] - h[:, 2]) * length[1] / span**3
    macro = np.r_[
        v.ravel() / 100, length / 150, tangent[1], c["loaded"].sum() / 15, c["fixed"].sum() / 15
    ]
    src, dst, edge, coef, local = stencil(c, x)
    n = len(x)
    outer = np.column_stack(
        [
            x / 100,
            h / 100,
            np.exp(-h / 12),
            r / 150,
            10 / (r + 10),
            (w / (r[..., None] + 1)).reshape(n, -1),
            c["fixed"],
            c["loaded"],
            c["corner"],
            6 * lever * bend[:, None],
            length[1] / span,
            np.broadcast_to(macro, (n, len(macro))),
        ]
    )
    if kind not in ("contour", "mask"):
        raise ValueError(kind)
    hole = contour_fields(x, c["loops"]) if kind == "contour" else np.zeros((n, 47))
    features = np.column_stack((outer, local, c["hole"], hole))
    return {"x": features, "src": src, "dst": dst, "edge": edge, "coef": coef}
