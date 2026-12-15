"""Check reported values by recomputing the corresponding experiments."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from single_probe.calibrate import score_path
from single_probe.data import identity, iter_meshes
from single_probe.diffusion import certificate_scores, summary
from single_probe.paths import QI, SI, STATES, design_scores

# Columns are nearest, zero-mean kernel and kernel with a fitted trend, in percent.
FIELD_TARGETS = {
    1: {
        "cyclic": (4.46, 3.42, 1.06),
        "random": (8.61, 15.20, 4.93),
        "runs": (20.83, 73.49, 16.81),
        "block": (5.27, 3.42, 1.29),
        "repeat": (4.34, 2.29, 0.79),
    },
    2: {
        "runs": (15.94, 59.58, 12.14),
        "cyclic": (7.79, 11.00, 4.02),
        "random": (7.83, 11.35, 4.13),
        "pairs": (7.12, 8.54, 3.27),
        "repeat": (7.80, 10.56, 3.97),
    },
    4: {
        "runs": (20.44, 76.95, 16.13),
        "cyclic": (19.18, 68.60, 15.67),
        "random": (19.07, 68.90, 15.69),
        "pairs": (18.74, 66.64, 15.57),
        "repeat": (19.11, 68.52, 15.68),
    },
}


def check_diffusion():
    for dim, table in FIELD_TARGETS.items():
        rows, means = summary(dim)
        for name, target in table.items():
            values = [means[name][k] for k in ("nearest", "kernel", "trend")]
            np.testing.assert_allclose(values, target, rtol=0, atol=0.005)
        print(f"Passed {dim}D diffusion   {len(rows)} design and family pairs", flush=True)
    certificates = list(certificate_scores())
    for name, radius, error in [
        ("cyclic", 0.268, 0.068),
        ("mixed", 0.447, 0.052),
        ("skew", 2.782, 0.415),
    ]:
        r = next(x for x in certificates if x["design"] == name and x["noise"] == 0.002)
        np.testing.assert_allclose([r["radius"], r["error"]], [radius, error], rtol=0, atol=0.0005)
    gap = max(r["max_gap"] for r in certificates)
    if gap >= 1.0e-7:
        raise ArithmeticError("The LP certificate residual exceeds tolerance")
    print(
        f"Passed {len(certificates) * 64 * 4} linear programs   maximum residual {gap:.2e}",
        flush=True,
    )


def check_meshes(folder):
    seen = set()
    for name, expected in [
        ("train", (2900, 925194, 1606447)),
        ("validation", (630, 201788, 351899)),
        ("benchmark", (480, 155567, 269158)),
        ("replication", (240, 76711, 132578)),
    ]:
        counts = np.zeros(3, dtype=int)
        families = Counter()
        for c in iter_meshes(folder / f"{name}.npz"):
            key = identity(c)
            if key in seen:
                raise ValueError("Repeated outer plate geometry")
            seen.add(key)
            counts += [1, len(c["xy"]), len(c["tri"])]
            families[c["family"]] += 1
        np.testing.assert_array_equal(counts, expected)
        if name in ("benchmark", "replication"):
            np.testing.assert_array_equal(sorted(families.values()), [expected[0] // 12] * 12)
        else:
            groups = (300, 50, 200) if name == "train" else (40, 30, 30)
            np.testing.assert_array_equal(
                sorted(families.values()), sorted(np.repeat(groups, [6, 10, 3]))
            )
        print(f"Passed {name}   {counts[0]} plates, {counts[1]} nodes", flush=True)


def check_paths(folder):
    fields, errors = [], []
    families = Counter()
    ids = set()
    for path in sorted(folder.glob("plate_*.npz")):
        with np.load(path, allow_pickle=False) as f:
            np.testing.assert_equal(int(f["level"]), 2)
            np.testing.assert_array_equal(f["states"], STATES)
            np.testing.assert_array_equal(f["sites"], SI)
            np.testing.assert_array_equal(f["queries"], QI)
            families[str(f["family"])] += 1
            ids.add(int(f["index"]))
            A = f["A"]
            fields.extend(design_scores(A))
            rows, _ = score_path(A[:, :, :2])
            errors.extend(rows)
    np.testing.assert_array_equal(sorted(families.values()), [2] * 12)
    np.testing.assert_equal(len(ids), 24)
    for name, expected in [("balanced", 5.79), ("block", 3.69), ("cycle", 3.26)]:
        value = np.mean([r["rms_pct"] for r in fields if r["design"] == name and r["modes"] == 4])
        np.testing.assert_allclose(value, expected, atol=0.005, rtol=0)
        print(f"Passed 4-mode {name}   {value:.4f}%")
    for m, rule, expected, tol in [
        (2, "nearest", 15.95, 0.005),
        (16, "nearest", 1.57, 0.005),
        (16, "linear", 0.039, 0.0005),
    ]:
        value = np.mean([r["signed_pct"] for r in errors if r["probes"] == m and r["rule"] == rule])
        np.testing.assert_allclose(value, expected, atol=tol, rtol=0)
        print(f"Passed {m}-probe {rule} recovery   {value:.5f}%")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, help="Study-profile mesh directory")
    p.add_argument("--paths", type=Path, help="Directory of 24 solved paths at refinement level 2")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        if args.data is None and args.paths is None:
            check_diffusion()
        if args.data is not None:
            check_meshes(args.data)
        if args.paths is not None:
            check_paths(args.paths)
