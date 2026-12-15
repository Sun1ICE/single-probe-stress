"""Quadratic stress operators on registered deformation paths (Sections 5.4 and 6.1)."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .coverage import design
from .data import iter_meshes
from .geometry import frame
from .tractions import patch_modes

SITES = (np.arange(16) + 0.5) / 16
QUERIES = (np.arange(64) + 0.5) / 64
STATES = np.sort(np.r_[SITES, QUERIES])
SI = np.searchsorted(STATES, SITES)
QI = np.searchsorted(STATES, QUERIES)


def stretch(x, v, t):
    """Preserve connectivity and stretch in the inward clamp-normal direction."""
    normal = frame(v)[:, 0]
    origin = (v[0] + v[3]) / 2
    transform = np.eye(2) + (0.5 * t - 0.25) * np.outer(normal, normal)
    return origin + (x - origin) @ transform, origin + (v - origin) @ transform


def first_in_families(source, per_family=2):
    """Use benchmark order and at most two plates of each family in the study."""
    counts = Counter()
    for i, c in enumerate(iter_meshes(source)):
        family = c["family"]
        if counts[family] < per_family:
            yield i, c
            counts[family] += 1


@lru_cache(maxsize=8)
def probabilities(d, rule):
    return design(len(SITES), d, rule)[:3]


def design_scores(A):
    """Average squared field errors over the assignment law before taking a root."""
    rows = []
    for d in (2, 4):
        operator = A[:, :, :d]
        denominator = np.sum(operator[QI] ** 2)
        sq = np.zeros((len(QI), len(SI)))
        for j in range(d):
            delta = operator[QI, None, :, j] - operator[SI, :, j]
            sq += np.sum(delta**2, axis=2)
        for rule in ("runs", "balanced", "block", "cycle"):
            w, ratio, ideal = probabilities(d, rule)
            rows.append(
                {
                    "modes": d,
                    "design": rule,
                    "coverage_ratio": float(ratio.mean()),
                    "ideal_pct": 100 * float(ideal.mean()),
                    "rms_pct": 100 * float(np.sqrt(np.sum(sq * w) / denominator)),
                }
            )
    return rows


def solve_path(args):
    index, c, out, level = args
    operators, checks = [], []
    with threadpool_limits(limits=1):
        for i, t in enumerate(STATES):
            x, v = stretch(c["xy"], c["vertices"], t)
            A, residual = patch_modes(x, c["tri"], v, check=i == 0, level=level)
            operators.append(A)
            checks.append(residual)
        fields = np.stack(operators)
        rows = design_scores(fields)
    # Reference fields are for scoring only. A physical observation is A[i] @ u[i].
    path = out / f"plate_{index:04d}.npz"
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            A=fields,
            states=STATES,
            sites=SI,
            queries=QI,
            checks=checks,
            index=index,
            family=c["family"],
            level=level,
            xy=c["xy"],
            tri=c["tri"],
            vertices=c["vertices"],
            hole=c["hole"],
        )
    return [dict(plate=index, family=c["family"], **row) for row in rows]


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(source, out, level=0, count=1, workers=1):
    if count < 1 or workers < 1 or level not in (0, 1, 2, 3):
        raise ValueError("Check the requested path count, workers and refinement")
    from itertools import islice

    jobs = [(i, c, out, level) for i, c in islice(first_in_families(source), count)]
    if len(jobs) != count:
        raise ValueError(f"Only {len(jobs)} paths are available in this mesh collection")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, results in enumerate(pool.map(solve_path, jobs)):
            rows.extend(results)
            print(
                f"Path {j + 1}/{count}   plate {results[0]['plate']}   {results[0]['family']}",
                flush=True,
            )
    summary = []
    print("Modes  Design        Coverage    Ideal (%)    RMS (%)")
    for d, rule in dict.fromkeys((r["modes"], r["design"]) for r in rows):
        group = [r for r in rows if r["modes"] == d and r["design"] == rule]
        means = {
            k: np.mean([r[k] for r in group]) for k in ("coverage_ratio", "ideal_pct", "rms_pct")
        }
        summary.append(dict(modes=d, design=rule, **means))
        print(
            f"{d:5d}  {rule:10s} {means['coverage_ratio']:10.3f} {means['ideal_pct']:12.2f} {means['rms_pct']:10.3f}"
        )
    write_csv(out / "paths.csv", rows)
    write_csv(out / "summary.csv", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh", type=Path, required=True, help="Generated benchmark.npz")
    p.add_argument("--out", type=Path, required=True, help="New path directory")
    p.add_argument(
        "--level", type=int, choices=range(4), default=0, help="Use 2 for h/4 patch averages"
    )
    p.add_argument(
        "--count", type=int, default=1, help="Use 24 for the complete benchmark experiment"
    )
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    run(args.mesh, args.out, args.level, args.count, args.workers)


if __name__ == "__main__":
    main()
