"""Evaluate held-out plates using pooled nodal error and continuous load decisions."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import cst, quadratic
from .data import iter_meshes
from .geometry import frame, rotate_tensor
from .mechanics import angles, decision, von_mises
from .paths import write_csv
from .predict import Predictor
from .tractions import linear_modes


def reference(c, target):
    """Global operator in MPa/N, or MPa per N/mm for four consistent tractions."""
    if target == "four":
        local = linear_modes(c)[0]
        Q = frame(c["vertices"])
        return rotate_tensor(local.transpose(0, 2, 1), Q.T).transpose(0, 2, 1) / 14
    loads = 2000 * np.eye(2)
    if target == "cst":
        return cst.solve(c, loads)[0] / 2000
    if target not in ("p1", "q1", "q2"):
        raise ValueError("Unknown reference field")
    level = {"p1": 0, "q1": 1, "q2": 2}[target]
    return (
        quadratic.stress(
            c["xy"], c["tri"], c["vertices"], loads, level=level, linear=target == "p1"
        )[0]
        / 2000
    )


def external(path, cases):
    """Read signed global columns in MPa/N in the supplied mesh node order."""
    with np.load(path, allow_pickle=False) as f:
        counts, op = f["n"], f["operator"]
        ids = f["test_index"] if "test_index" in f else np.arange(len(cases))
        if (
            counts.shape != (len(cases),)
            or ids.shape != counts.shape
            or ids.dtype.kind not in "iu"
            or not np.array_equal(np.sort(ids), np.arange(len(cases)))
            or not np.array_equal(counts, [len(cases[i]["xy"]) for i in ids])
            or op.shape != (int(counts.sum()), 3, 2)
            or not np.isfinite(op).all()
        ):
            raise ValueError("External reference does not match the mesh collection")
        if "family" in f and not np.array_equal(f["family"], [cases[i]["family"] for i in ids]):
            raise ValueError("External reference family mismatch")
        if "vertices" in f:
            np.testing.assert_allclose(
                f["vertices"], np.stack([cases[i]["vertices"] for i in ids]), atol=1e-8, rtol=0
            )
    parts = np.split(op, np.cumsum(counts.astype(int))[:-1])
    return [parts[i] for i in np.argsort(ids)]


def errors(y, truth, rim):
    """Unnormalized sums for aggregation across plates of different sizes."""
    y_vm = von_mises(y)
    t_vm = von_mises(truth)
    sq = (y_vm - t_vm) ** 2
    den = t_vm**2
    return {
        "full_sq": float(sq.sum()),
        "full_den": float(den.sum()),
        "rim_sq": float(sq[rim].sum()),
        "rim_den": float(den[rim].sum()),
        "signed_sq": float(np.sum((y - truth) ** 2)),
        "signed_den": float(np.sum(truth**2)),
    }


def summarize(rows):
    result = {
        "plates": len(rows),
        "nodes": sum(r["nodes"] for r in rows),
        "rim_nodes": sum(r["rim_nodes"] for r in rows),
    }
    for field in ("full", "rim", "signed"):
        num = sum(row[field + "_sq"] for row in rows)
        den = sum(row[field + "_den"] for row in rows)
        if den <= 0:
            raise ValueError(f"Relative {field} error requires a nonzero reference")
        result[field + "_pct"] = 100 * (num / den) ** 0.5
    if "loss_pct" in rows[0]:
        result.update(
            mean_direction_loss_pct=float(np.mean([r["loss_pct"] for r in rows])),
            mean_peak_error_pct=float(np.mean([r["peak_error_pct"] for r in rows])),
            hotspot_match_pct=100 * float(np.mean([r["same_node"] for r in rows])),
        )
    return result


def evaluate(model, cases, target="cst", batch=12, external_fields=None, magnitude=2000.0):
    if (target == "four") != (model.modes == 4):
        raise ValueError("Four-mode models and references must be paired")
    if not cases or batch < 1 or not np.isfinite(magnitude) or magnitude <= 0:
        raise ValueError("Use a positive magnitude, batch size and a nonempty evaluation set")
    if model.modes == 4:
        if external_fields is not None or magnitude != 2000.0:
            raise ValueError("The four-mode evaluation uses its own 14 N/mm traction basis")
        # Eight distinct mixtures up to an overall sign.
        loads = (14.0 / 4) * np.array(
            [[1.0, *signs] for signs in itertools.product((1.0, -1.0), repeat=3)]
        )
    else:
        loads = angles(magnitude)
    rows = []
    for start in range(0, len(cases), batch):
        group = cases[start : start + batch]
        if model.linear:
            A = model.operator(group)
            predictions = (A @ loads.T).transpose(0, 2, 1)
        else:
            predictions = model.predict(group, loads)
        offset = 0
        for i, c in enumerate(group, start):
            stop = offset + len(c["xy"])
            rim = c["hole"]
            R = reference(c, target) if external_fields is None else external_fields[i]
            truth = (R @ loads.T).transpose(0, 2, 1)
            row = dict(
                plate=i,
                family=c["family"],
                nodes=len(rim),
                rim_nodes=int(rim.sum()),
                **errors(predictions[offset:stop], truth, rim),
            )
            if model.linear and model.modes == 2:
                row.update(decision(A[offset:stop], R, rim, magnitude))
            rows.append(row)
            offset = stop
    return rows, summarize(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--mesh", required=True, type=Path)
    p.add_argument(
        "--target",
        choices=("cst", "p1", "q1", "q2", "four"),
        help="Defaults to the training observable",
    )
    p.add_argument(
        "--reference", type=Path, help="Optional external two-column reference archive in MPa/N"
    )
    p.add_argument("--magnitude", type=float, default=2000.0, help="Two-input resultant in N")
    p.add_argument("--out", type=Path, help="New directory for scores and per-plate sums")
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if args.reference and args.target:
        p.error("Choose either an external reference or a generated target")
    torch.set_num_threads(args.threads)
    model = Predictor(args.model, args.device)
    target = args.target or model.config.get("target", "cst")
    with threadpool_limits(limits=1, user_api="blas"):
        cases = list(iter_meshes(args.mesh))
        fields = external(args.reference, cases) if args.reference else None
        rows, scores = evaluate(model, cases, target, args.batch, fields, args.magnitude)
    scores.update(
        model=model.name,
        reference="external" if args.reference else target,
        queries=8 if model.modes == 4 else 12,
    )
    if model.modes == 2:
        scores["magnitude_N"] = args.magnitude
    text = json.dumps(scores, indent=2, allow_nan=False)
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        write_csv(args.out / "plates.csv", rows)
        (args.out / "scores.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
