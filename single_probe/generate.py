"""Regenerate the geometry splits, with one oblique force per plate."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .data import identity, save_meshes
from .mesh import from_mesh

SPLITS = ("train", "validation", "benchmark", "replication")
# Counts *per family*, in the order standard, clearance, superellipse.
COUNTS = {
    "demo": {"train": (3, 1, 4), "validation": (1, 1, 1), "benchmark": 1, "replication": 1},
    "study": {
        "train": (300, 50, 200),
        "validation": (40, 30, 30),
        "benchmark": 40,
        "replication": 20,
    },
}


@contextmanager
def mesher():
    """Use a dedicated, single-threaded session and leave existing Gmsh models intact."""
    from . import _sampling as gm

    if gm.gmsh.isInitialized():
        raise RuntimeError("Run generation in a new process to protect the active Gmsh model")
    gm.gmsh.initialize([], readConfigFiles=False)
    try:
        options = {
            "General.Terminal": 0,
            "General.NumThreads": 1,
            "Mesh.Algorithm": 6,
            "Mesh.MeshSizeExtendFromBoundary": 0,
            "Mesh.MeshSizeMax": 10.0,
            "Mesh.RandomSeed": 1,
            "Mesh.Smoothing": 3,
        }
        for name, value in options.items():
            gm.gmsh.option.setNumber(name, value)
        yield gm
    finally:
        gm.gmsh.finalize()


def sample(gm, family, key):
    """Generate an accepted mesh and its independently drawn oblique force."""
    rng = np.random.default_rng(key)
    for _ in range(500):
        layout = gm.placement(rng, family)
        if layout is None:
            continue
        v, holes, _, _ = layout
        xy, tri = gm.mesh(v, holes)
        if gm.audit(xy, tri, v, holes)["min_angle_deg"] >= 21:
            break
    else:
        raise RuntimeError(f"Failed to mesh {family} with key {key}")
    case = from_mesh(xy, tri, v, rng.uniform(1000.0, 2000.0, 2))
    if len(case["loops"]) != int(family[-1]):
        raise RuntimeError("The mesh has the wrong number of holes")
    return dict(case, family=family)


def _regular(gm, families, size, seed, split):
    rows = [(i, k) for i in range(len(families)) for k in range(size)]
    np.random.default_rng([seed, split, 9876]).shuffle(rows)
    for i, k in rows:
        yield sample(gm, families[i], [seed, split, i, k])


def _clearance(gm, size, split):
    rows = [(i, j, k) for i in range(2) for j in range(5) for k in range(size)]
    np.random.default_rng([62841379, split, 91]).shuffle(rows)
    for i, j, k in rows:
        key = [62841379, split, i, j, k]
        shape = ("circle", "square")[i]
        lower = 10 * (j + 1)
        xy, tri, v, _ = gm.clearance_layout(np.random.default_rng(key), shape, lower)
        force = np.random.default_rng(key + [113]).uniform(1000.0, 2000.0, 2)
        yield dict(from_mesh(xy, tri, v, force), family=f"gap_{shape}_{lower}")


def cases(gm, split, profile="demo"):
    """Yield geometry-only cases. Each sampling key is independent of the loop order."""
    count = COUNTS[profile][split]
    if split in ("train", "validation"):
        sid = SPLITS.index(split)
        standard, gap, extra = count
        yield from _regular(gm, gm.BASE, standard, 20261212, sid)
        yield from _clearance(gm, gap, sid)
        yield from _regular(gm, gm.EXTRA, extra, 13072107, sid)
    elif split == "benchmark":
        yield from _regular(gm, gm.TEST, count, 13072107, 2)
    else:
        for i, family in enumerate(gm.TEST):
            for k in range(count):
                yield sample(gm, family, [73191421, 10, i, k])


def generate(out, profile="demo", splits=SPLITS):
    """Write new archives only and check that the outer plates are disjoint."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    with mesher() as gm:
        report = {
            "gmsh": gm.gmsh.__version__,
            "numpy": np.__version__,
            "profile": profile,
            "splits": {},
        }
        for split in splits:
            collection = []
            for c in cases(gm, split, profile):
                key = identity(c)
                if key in seen:
                    raise RuntimeError("Repeated outer geometry across samples")
                seen.add(key)
                collection.append(c)
            path = out / f"{split}.npz"
            record = save_meshes(path, collection)
            record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            report["splits"][split] = record
            print(
                f"{split:12s} {len(collection):5d} plates, {record['nodes']:7d} nodes", flush=True
            )
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New directory for mesh archives")
    parser.add_argument("--profile", choices=COUNTS, default="demo")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    args = parser.parse_args()
    generate(args.out, args.profile, args.splits)


if __name__ == "__main__":
    main()
