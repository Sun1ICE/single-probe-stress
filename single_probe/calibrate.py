"""Recover two signed columns on a path and optionally correct a fixed model."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .geometry import frame, norm, rotate_tensor
from .mechanics import decision, upper_bound, von_mises
from .mesh import from_mesh
from .paths import QI, QUERIES, SI, SITES, STATES, stretch, write_csv
from .recovery import line_weights, observation, recover


def designs():
    """Two central offsets when a smaller budget straddles the midpoint."""
    for m in (2, 4, 8, 16):
        stride = 16 // m
        labels = np.arange(m) % 2
        probes = np.eye(2)[labels]
        for offset in sorted({stride // 2, (stride - 1) // 2}):
            ids = offset + stride * np.arange(m)
            for rule in ("nearest",) if m == 2 else ("nearest", "linear"):
                weights = line_weights(SITES[ids], labels, QUERIES, 2, rule)
                yield m, offset, rule, SI[ids], probes, weights


def prior_fields(model, path):
    """Use only geometry and the fitted model to predict two 14 N/mm actions."""
    if model.modes != 2 or not model.linear:
        raise ValueError("Residual calibration here requires a two-input linear model")
    c = []
    loads = []
    Q = frame(path["vertices"])
    for t in STATES:
        x, v = stretch(path["xy"], path["vertices"], t)
        c.append(from_mesh(x, path["tri"], v))
        loads.append(14.0 * norm(v[2] - v[1]) * Q.T)
    fields = []
    for i in range(0, len(c), 10):
        s = model.predict(c[i : i + 10], np.stack(loads[i : i + 10]))
        local = rotate_tensor(s, Q).transpose(0, 2, 1)
        fields.append(local.reshape(len(c[i : i + 10]), -1, 2))
    return np.concatenate(fields)


def direction_audit(A, prior, estimate, rim):
    """Retrospective finite-catalogue bounds, computed only after prediction."""
    residual = (A - prior).reshape(len(A), -1, 3, 2)
    increments = np.diff(residual, axis=0).transpose(0, 1, 3, 2)
    slope = (von_mises(increments) / np.diff(STATES)[:, None, None]).max(axis=(0, 2))
    distance = np.stack([abs(QUERIES[:, None] - SITES[j::2]).min(1) for j in range(2)], axis=-1)
    rows = []
    for q, pred, t, d in zip(QUERIES, estimate, A[QI], distance, strict=True):
        predicted = pred.reshape(-1, 3, 2)
        reference = t.reshape(-1, 3, 2)
        tolerance = slope[:, None] * d[None, :]
        observed_error = von_mises((predicted - reference).transpose(0, 2, 1))
        if np.any(observed_error > tolerance + 1.0e-8):
            raise ArithmeticError("Retrospective slope check failed")
        score = decision(predicted, reference, rim, 1.0)
        bounds = upper_bound(predicted, rim, tolerance, 1.0)
        if score["loss_pct"] > bounds["refined_pct"] + 1.0e-8 or (
            bounds["certified"] and not score["same_node"]
        ):
            raise ArithmeticError("Retrospective direction certificate failed")
        rows.append(dict(query=q, **score, **bounds))
    return rows


def score_path(A, prior=None):
    """Return signed recovery errors and the 16-site nearest estimate.

    A is the full reference catalogue. Each design observes only its
    selected actions. Query fields enter the scoring expressions alone.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 3 or len(A) != len(STATES) or A.shape[-1] != 2:
        raise ValueError("Use a signed operator catalogue of shape [80, outputs, 2]")
    if prior is not None and np.shape(prior) != A.shape:
        raise ValueError("The prior and reference must use the same output space")
    denominator = np.linalg.norm(A[QI])
    if not denominator:
        raise ValueError("Relative errors require a nonzero reference")
    rows = []
    for m, offset, method, sites, U, W in designs():
        y = observation(A[sites], U)
        kwargs = {}
        if prior is not None:
            kwargs = {"prior_observed": observation(prior[sites], U), "prior_queries": prior[QI]}
        estimate = recover(W, y, **kwargs)
        error = 100 * np.linalg.norm(estimate - A[QI]) / denominator
        # Independent zero-mean multiplicative perturbations of standard deviation 1%.
        variance = np.sum((W**2).sum((0, 1)) * (y * y).sum(1)) / denominator**2
        rows.append(
            {
                "probes": m,
                "offset": offset,
                "rule": method,
                "signed_pct": float(error),
                "gain1_rms_pct": float(np.sqrt(error**2 + variance)),
            }
        )
        if m == 16 and method == "nearest":
            nearest = estimate
    return rows, nearest


def run(folder, out, checkpoints=()):
    files = sorted(folder.glob("plate_*.npz"))
    if not files:
        raise ValueError("No path archives found. Run single_probe.paths first")
    models = [None]
    if checkpoints:
        import torch

        from .predict import Predictor

        torch.set_num_threads(2)
        models.extend(Predictor(p) for p in checkpoints)
    out.mkdir(parents=True, exist_ok=False)
    rows, decisions = [], []
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            data = dict(z)
        np.testing.assert_array_equal(data["states"], STATES)
        A = data["A"][:, :, :2]
        for j, model in enumerate(models):
            prior = prior_fields(model, data) if model is not None else None
            scores, estimate = score_path(A, prior)
            audit = direction_audit(A, 0.0 if prior is None else prior, estimate, data["hole"])
            info = {
                "plate": int(data["index"]),
                "family": str(data["family"]),
                "fit": j,
                "kind": "direct" if prior is None else "corrected",
            }
            rows.extend(dict(**info, **r) for r in scores)
            decisions.extend(dict(**info, **r) for r in audit)
    summary = []
    print("Probes   Rule      Estimate       Signed (%)   RMS with 1% gain noise (%)")
    for m, rule, kind in dict.fromkeys((r["probes"], r["rule"], r["kind"]) for r in rows):
        group = [r for r in rows if r["probes"] == m and r["rule"] == rule and r["kind"] == kind]
        exact = np.mean([r["signed_pct"] for r in group])
        gain = np.mean([r["gain1_rms_pct"] for r in group])
        summary.append(
            {"probes": m, "rule": rule, "kind": kind, "signed_pct": exact, "gain1_rms_pct": gain}
        )
        print(f"{m:6d}   {rule:9s} {kind:11s} {exact:12.5f} {gain:27.5f}")
    write_csv(out / "cases.csv", rows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "decisions.csv", decisions)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paths", type=Path, required=True, help="Output of single_probe.paths")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--prior", type=Path, nargs="+", default=[], help="Fixed linear model checkpoints"
    )
    args = p.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.paths, args.out, args.prior)


if __name__ == "__main__":
    main()
