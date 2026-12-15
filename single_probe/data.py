"""Geometry archives. No training or evaluation stresses are stored here."""

from pathlib import Path

import numpy as np

from .mesh import from_mesh


def save_meshes(path, cases):
    """Concatenate meshes while preserving local connectivity within each plate."""
    rows = [
        dict(
            n=len(c["xy"]),
            e=len(c["tri"]),
            **{k: c[k] for k in ("xy", "tri", "vertices", "force", "family")},
        )
        for c in cases
    ]
    if not rows:
        raise ValueError("Cannot store an empty mesh collection")
    packed = {
        k: (np.concatenate if k in ("xy", "tri") else np.stack)([row[k] for row in rows])
        for k in rows[0]
    }
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **packed)
    return {"plates": len(rows), "nodes": len(packed["xy"]), "elements": len(packed["tri"])}


def iter_meshes(path):
    """Read one split. Each returned plate has its own zero-based element indices."""
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in ("n", "e", "vertices", "force", "family", "xy", "tri")}
    i = j = 0
    for n, m, corners, force, family in zip(
        *(data[key] for key in ("n", "e", "vertices", "force", "family")), strict=True
    ):
        c = from_mesh(data["xy"][i : i + n], data["tri"][j : j + m], corners, force)
        c["family"] = str(family)
        yield c
        i += n
        j += m
    if i != len(data["xy"]) or j != len(data["tri"]):
        raise ValueError("Mesh counts disagree with the packed arrays")


def group(family):
    """Validation strata used to select a checkpoint."""
    if family.startswith("gap_"):
        return "clearance"
    if family.startswith("super"):
        return "super"
    return "standard"


def identity(c):
    """Identify an outer plate regardless of corner order and perforations."""
    return tuple(sorted(map(tuple, c["vertices"].round(5))))
