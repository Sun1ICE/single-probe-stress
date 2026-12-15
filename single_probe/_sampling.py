"""Polygon placement, clearance control and deterministic Gmsh triangulation."""

import math

import gmsh
import numpy as np

BASE = ("circle1", "square1", "circle2", "square2", "circle3", "square3")
HOLDOUT = ("mixed2", "mixed3", "ellipse2", "circle4")

SQ = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)


def length(x):
    return np.linalg.norm(x, axis=-1)


def polygon(rng, shape, count):
    theta = rng.uniform(0.0, 2 * np.pi)
    size = rng.uniform(*((26.0, 40.0) if count == 1 else (18.0, 32.0)))
    params = {"shape": shape, "theta_rad": theta}
    if shape == "square":
        per = round(size / 7.0)
        v = SQ * (size / 2.0)
        poly = (
            v[:, None]
            + (np.roll(v, -1, axis=0) - v)[:, None] * (np.arange(per) / per)[None, :, None]
        ).reshape(-1, 2)
        params.update(side=size)
    else:
        if shape == "circle":
            a = b = size / 2.0
            params.update(diameter=size)
        else:
            a = rng.uniform(14.0, 20.0)
            b = rng.uniform(0.5, 0.72) * a
            params.update(semiaxes=[a, b])
        # Nodes at approximately equal arc length on the exact conic.
        t = np.linspace(0.0, 2 * np.pi, 513)
        arc = np.r_[0.0, np.cumsum(length(np.diff(np.c_[a * np.cos(t), b * np.sin(t)], axis=0)))]
        n = max(8, round(arc[-1] / 7.0))
        phi = np.interp(np.arange(n) * arc[-1] / n, arc, t)
        poly = np.c_[a * np.cos(phi), b * np.sin(phi)]
    c, s = math.cos(theta), math.sin(theta)
    params["edges"] = len(poly)
    return poly @ [[c, s], [-s, c]], params


def standard_placement(rng, family):
    count = int(family[-1])
    shapes = [family[:-1]] * count
    if shapes[0] == "mixed":
        shapes = ["square", "circle"] + (
            [str(rng.choice(["circle", "square"]))] if count == 3 else []
        )
        rng.shuffle(shapes)
    v = SQ * rng.uniform(50.0, 100.0, (4, 2))
    edge = np.roll(v, -1, axis=0) - v
    normal = edge[:, ::-1] * [-1.0, 1.0] / length(edge)[:, None]
    assert np.min(((v[:, None] - v) * normal).sum(-1)) > -1.0e-8
    origin = (v * normal).sum(-1)
    # Separation is imposed on the actual polygonal boundaries used by TRIA3.
    holes, params, margins = [], [], []
    for shape in shapes:
        poly, h = polygon(rng, shape, count)
        for attempt in range(128):
            # Include off-centre locations. Most single holes are near the centre.
            centre = (
                rng.uniform(-22.0, 22.0, 2)
                if count == 1 and attempt == 0 and rng.random() < 0.65
                else rng.uniform(-66.0, 66.0, 2)
            )
            p = poly + centre
            margin = np.min(p @ normal.T - origin)
            if margin < 10.0:
                continue
            for q, prev in zip(holes, params):
                u = centre - prev["center"]
                # Projection onto the line joining the two centres gives a
                # conservative lower bound on clearance for arbitrary rotations.
                margin = min(margin, (np.min(p @ u) - np.max(q @ u)) / max(1.0e-12, length(u)))
                if margin < 10.0:
                    break
            if margin >= 10.0:
                params.append(dict(h, center=centre.tolist()))
                holes.append(p)
                margins.append(float(margin))
                break
        else:
            return None
    return v, holes, params, min(margins)


def mesh(v, holes):
    gmsh.clear()
    gmsh.model.add("plate")
    geo = gmsh.model.geo
    borders = []
    for j, poly in enumerate([v] + holes):
        points = [geo.addPoint(float(x), float(y), 0.0, 10.0) for x, y in poly]
        lines = []
        for k, tag in enumerate(points):
            seg = geo.addLine(points[k - 1], tag)
            steps = round(length(poly[k] - poly[k - 1]) / 10.0) if j == 0 else 1
            geo.mesh.setTransfiniteCurve(seg, steps + 1)
            lines.append(seg)
        borders.append(geo.addCurveLoop(lines))
    geo.addPlaneSurface(borders)
    geo.synchronize()
    gmsh.model.mesh.generate(2)
    ids, xyz, _ = gmsh.model.mesh.getNodes()
    _, cells = gmsh.model.mesh.getElementsByType(2)
    ids = ids.astype(np.int64)
    order = np.argsort(ids)
    xy = xyz.reshape(-1, 3)[order, :2].copy()
    tri = np.searchsorted(ids[order], cells.astype(np.int64)).reshape(-1, 3)
    assert np.array_equal(np.unique(tri), np.arange(len(xy)))
    assert np.max(abs(xy[:4] - v)) < 1.0e-8
    assert np.max(abs(xy[4 : 4 + sum(map(len, holes))] - np.vstack(holes))) < 1.0e-8
    return xy, tri


def audit(xy, tri, v, holes):
    co = xy[tri]
    a, b = co[:, 1] - co[:, 0], co[:, 2] - co[:, 0]
    twice = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    assert np.min(twice) > 1.0e-10

    def area(p):
        return abs(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1))) / 2.0

    assert abs(area(v) - sum(area(p) for p in holes) - twice.sum() / 2.0) < 1.0e-6
    sides = length(np.roll(co, -1, axis=1) - co)
    cosine = (np.roll(sides, 1, 1) ** 2 + sides**2 - np.roll(sides, -1, 1) ** 2) / (
        2.0 * np.roll(sides, 1, 1) * sides
    )
    angle = np.rad2deg(np.arccos(cosine.max().clip(-1, 1)))
    edge = np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _keys, cnt = np.unique(edge[:, 0] * len(xy) + edge[:, 1], return_counts=True)
    assert cnt.max() == 2
    assert len(xy) - len(cnt) + len(tri) == 1 - len(holes)
    exp = sum(round(length(d) / 10.0) for d in np.roll(v, -1, 0) - v) + sum(map(len, holes))
    assert np.sum(cnt == 1) == exp
    return {
        "nodes": len(xy),
        "triangles": len(tri),
        "min_angle_deg": float(angle),
        "min_side_mm": float(sides.min()),
        "max_side_mm": float(sides.max()),
        "mean_side_mm": float(sides.mean()),
    }


EXTRA = ("super1", "super2", "super3")
TEST = BASE + HOLDOUT + ("rectangle2", "hexagon2")


def superellipse(a, b, p):
    """Invert cumulative arc length by a dense polar quadrature.

    The polar formula stays regular at the extrema even for p > 2.
    Every final boundary node lies on |x/a|^p + |y/b|^p = 1.
    """

    def points(t):
        d = np.c_[np.cos(t), np.sin(t)]
        return d * np.sum(np.abs(d / [a, b]) ** p, axis=1, keepdims=True) ** (-1 / p)

    t = np.linspace(0, 2 * np.pi, 8193)
    arc = np.r_[0.0, length(np.diff(points(t), axis=0)).cumsum()]
    n = max(8, round(arc[-1] / 7))
    return points(np.interp(arc[-1] * np.arange(n) / n, arc, t))


def subdivide(corners):
    sections = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        sections.append(np.linspace(a, b, round(length(b - a) / 7), endpoint=False))
    return np.vstack(sections)


def extended_polygon(rng, shape):
    theta = rng.uniform(0, 2 * np.pi)
    params = {"shape": shape, "theta_rad": theta}
    if shape == "super":
        a = rng.uniform(12.0, 20.0)
        b = a * rng.uniform(0.48, 1.0)
        p = rng.uniform(1.7, 4.8)
        poly = superellipse(a, b, p)
        params.update(semiaxes=[a, b], exponent=p)
    elif shape == "rectangle":
        long = rng.uniform(24.0, 34.0)
        short = long * rng.uniform(0.6, 0.9)
        poly = subdivide(SQ * [long / 2, short / 2])
        params.update(sides=[long, short])
    elif shape == "hexagon":
        diameter = rng.uniform(24.0, 34.0)
        phi = np.arange(6) * np.pi / 3.0
        poly = subdivide(np.c_[np.cos(phi), np.sin(phi)] * (diameter / 2))
        params.update(diameter=diameter)
    else:
        raise ValueError(shape)
    c, s = np.cos(theta), np.sin(theta)
    params["edges"] = len(poly)
    return poly @ [[c, s], [-s, c]], params


def placement(rng, family):
    # Leave the sampling rule for the ten common families completely intact.
    if family in BASE + HOLDOUT:
        return standard_placement(rng, family)
    v = SQ * rng.uniform(50.0, 100.0, (4, 2))
    edge = np.roll(v, -1, axis=0) - v
    normal = edge[:, ::-1] * [-1.0, 1.0] / length(edge)[:, None]
    origin = (v * normal).sum(-1)
    count = int(family[-1])
    holes, params, clear = [], [], []
    for _ in range(count):
        poly, h = extended_polygon(rng, family[:-1])
        for attempt in range(128):
            near = count == 1 and attempt == 0 and rng.random() < 0.65
            centre = rng.uniform(-22.0, 22.0, 2) if near else rng.uniform(-66.0, 66.0, 2)
            points = poly + centre
            margin = float(np.min(points @ normal.T - origin))
            if margin < 10.0:
                continue
            for q, old in zip(holes, params):
                u = centre - old["center"]
                margin = min(
                    margin, float((np.min(points @ u) - np.max(q @ u)) / max(1e-12, length(u)))
                )
            if margin >= 10.0:
                params.append(dict(h, center=centre.tolist()))
                holes.append(points)
                clear.append(margin)
                break
        else:
            return None
    return v, holes, params, min(clear)


def clearance_layout(rng, shape, lo):
    # A uniform target within each 10 mm interval. Resample the geometry (not the target)
    # until a ray from the mean of the four corners can end at this clearance.
    gap = float(rng.uniform(lo, lo + 10))
    for j in range(5000):
        corners = SQ * rng.uniform(50.0, 100.0, (4, 2))
        edges = np.roll(corners, -1, axis=0) - corners
        inward = edges[:, ::-1] * [-1.0, 1.0] / length(edges)[:, None]
        if np.min(((corners[:, None] - corners) * inward).sum(-1)) < -1.0e-8:
            continue
        h0, params = polygon(rng, shape, 1)
        origin = corners.mean(0)

        def clearance(h, corners=corners, inward=inward):
            return (((h[:, None] - corners) * inward).sum(-1)).min(0)

        m0 = clearance(h0 + origin)
        if m0.min() <= gap:
            continue
        theta = rng.uniform(0.0, 2 * np.pi)
        u = np.array([np.cos(theta), np.sin(theta)])
        d = -(inward @ u)
        ok = d > 1e-12
        shift = ((m0[ok] - gap) / d[ok]).min()
        centre = origin + u * shift
        h = h0 + centre
        m = clearance(h)
        assert abs(m.min() - gap) < 1.0e-9
        x, t = mesh(corners, [h])
        q = audit(x, t, corners, [h])
        if q["min_angle_deg"] < 21.0:
            continue
        return (
            x,
            t,
            corners,
            dict(
                **params,
                center=centre.tolist(),
                clearance_mm=gap,
                nearest_edge=int(m.argmin()),
                ray_rad=float(theta),
                attempts=j + 1,
                **q,
            ),
        )
    raise RuntimeError(("rejection", shape, gap))
