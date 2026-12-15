"""Rebuild a small split and run the complete workflow using disposable output paths."""

import numpy as np
import pytest

from single_probe.calibrate import direction_audit, score_path
from single_probe.data import identity, iter_meshes
from single_probe.generate import generate
from single_probe.paths import QI, SI, run


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    pytest.importorskip("gmsh")
    folder = tmp_path_factory.mktemp("cases") / "meshes"
    generate(folder)
    return folder


def test_disjoint_geometry_splits(library):
    seen = set()
    for name, count in [("train", 40), ("validation", 19), ("benchmark", 12), ("replication", 12)]:
        path = library / f"{name}.npz"
        with np.load(path, allow_pickle=False) as data:
            assert set(data.files) == {"n", "e", "family", "vertices", "force", "xy", "tri"}
        cases = list(iter_meshes(path))
        assert len(cases) == count
        for c in cases:
            assert c["hole"].any() and identity(c) not in seen
            seen.add(identity(c))
    assert len(seen) == 83


def test_path_and_recovery(library, tmp_path):
    out = tmp_path / "paths"
    summary = run(library / "benchmark.npz", out)
    assert len(summary) == 8
    with np.load(next(out.glob("plate_*.npz"))) as f:
        A = f["A"][:, :, :2]
        assert len(A) == 80 and not set(SI) & set(QI)
        rows, estimate = score_path(A)
        assert len(rows) == 12
        results = direction_audit(A, 0.0, estimate, f["hole"])
        assert len(results) == 64
        assert all(r["loss_pct"] <= r["refined_pct"] + 1e-8 for r in results)
        assert rows[-1]["signed_pct"] < rows[0]["signed_pct"]


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--model", "matrix4", "--target", "four", "--design", "diameter", "--last"],
        ["--model", "direct", "--design", "pairs", "--augment", "scale"],
    ],
)
def test_small_fit_reload_and_score(library, tmp_path, extra):
    torch = pytest.importorskip("torch")
    from single_probe.evaluate import evaluate
    from single_probe.predict import Predictor
    from single_probe.train import parser, train

    out = tmp_path / "fit"
    args = parser().parse_args(
        [
            "--data",
            str(library),
            "--out",
            str(out),
            "--budget",
            "8",
            "--epochs",
            "2",
            "--batch",
            "4",
            "--threads",
            "1",
            *extra,
        ]
    )
    saved = train(args)
    assert saved["config"]["train_count"] == 8
    assert saved["config"]["validation_count"] == (0 if args.last else 19)
    fits = Predictor(out / "model.pt")
    cases = list(iter_meshes(library / "benchmark.npz"))[:2]
    rows, summary = evaluate(fits, cases, args.target, batch=2)
    assert len(rows) == 2
    assert all(np.isfinite(v) for v in summary.values())
    assert ("hotspot_match_pct" in summary) == (fits.linear and fits.modes == 2)
    assert torch.get_num_threads() == 1
