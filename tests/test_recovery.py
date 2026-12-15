"""Recovery identities, metric designs, and numerical results that need no archive."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from single_probe.allocation import assign_four, closest_pairs, diameter_groups, standardize, subset
from single_probe.coverage import check, design
from single_probe.diffusion import line_certificate, summary
from single_probe.recovery import (
    catalogue,
    certificate,
    cyclic,
    line_weights,
    nearest,
    observation,
    recover,
)


@pytest.mark.parametrize("d", [2, 3, 4, 8])
def test_cycle_unknown_query_and_repeated_sites(d):
    rng = np.random.default_rng(71)
    x = rng.random(48)
    x[:d] = x[0]
    t = np.r_[x[0], rng.random(128)]
    D = abs(t[:, None] - x)
    choice, radius = nearest(D, cyclic(x, d), d)
    np.testing.assert_allclose(radius, np.partition(D, d - 1, axis=1)[:, d - 1])
    assert choice.shape == (len(t), d)
    assert radius[0] == 0


@pytest.mark.parametrize("d", [2, 4, 9])
def test_finite_catalogue_bound(d):
    rng = np.random.default_rng(12)
    x, t = rng.normal(size=(53, 5)), rng.normal(size=(79, 5))
    D = cdist(t, x)
    labels = catalogue(D, d)
    _, c = nearest(D, labels, d)
    r = np.partition(D, d - 1, axis=1)[:, d - 1]
    assert np.all((c >= r - 1e-12) & (c <= 3 * r + 1e-12))


def test_noisy_coordinate_lp_and_mixture():
    sites = np.array([0.12, 0.31, 0.47, 0.73, 0.86, 0.9])
    D = abs(sites[:, None] - sites)
    U = np.eye(2)[cyclic(sites, 2)]
    t = 0.42
    radius, W = certificate(U, D, abs(t - sites), 1.8, 0.02)
    np.testing.assert_allclose(W @ U, np.eye(2))
    expected = abs(t - sites).reshape(-1, 2).min(0) * 1.8 + 0.02
    np.testing.assert_allclose(radius, expected)
    U = np.array([[0.5, 0.5], [-0.5, 0.5]] * 3)
    r_general, w_general = certificate(U, D, abs(t - sites), 1.8, 0.02)
    w_line, r_line, gap = line_certificate(sites, U, t, 1.8, 0.02)
    np.testing.assert_allclose(r_general, r_line, atol=1e-9)
    np.testing.assert_allclose(w_general @ U, np.eye(2), atol=1e-9)
    np.testing.assert_allclose(w_line @ U, np.eye(2), atol=1e-9)
    assert gap < 1.0e-8


def test_lp_rejects_missing_column_or_oversized_probe():
    for U in (np.ones((3, 2)) * 0.5, np.eye(3) * 2):
        with pytest.raises(ValueError):
            certificate(U, np.ones((3, 3)) - np.eye(3), np.ones(3), 1.0)


def test_sparse_prior_and_linear_extrapolation():
    sites = np.array([0.10, 0.25, 0.6, 0.9])
    queries = np.array([0.0, 0.5, 1.0])
    labels = cyclic(sites, 2)
    U = np.eye(2)[labels]

    def operator(x):
        return np.arange(12.0).reshape(1, 2, 3, 2) + x[:, None, None, None] * np.array([2.0, -3.0])

    obs = observation(operator(sites), U)
    W = line_weights(sites, labels, queries, 2, "linear")
    np.testing.assert_allclose(recover(W, obs), operator(queries), atol=1e-12)
    delta = np.array([[-0.2, 0.5], [0.6, 0.4], [1.0, -0.3]])
    near = line_weights(sites, labels, queries, 2)
    pred = recover(
        near,
        obs,
        prior_observed=observation(operator(sites) + delta, U),
        prior_queries=operator(queries) + delta,
    )
    np.testing.assert_allclose(pred, operator(queries), atol=1e-12)
    with pytest.raises(ValueError):
        line_weights(sites[:2], labels[:2], queries, 2, "linear")
    with pytest.raises(ValueError):
        recover(near, obs, prior_observed=obs)


def test_diameter_groups_match_exhaustive_removal():
    x = np.random.default_rng(105).normal(size=(12, 9))
    x[:, 0] = 0.0
    z = standardize(x)
    D = cdist(z, z)
    rest = set(range(len(x)))
    for group in diameter_groups(x):

        def diameter(ids):
            return D[np.ix_(ids, ids)].max()

        np.testing.assert_allclose(diameter(group), min(map(diameter, combinations(rest, 4))))
        rest.difference_update(group)
    assert not rest
    for rule in ("runs", "cycle", "random", "group", "diameter"):
        labels = assign_four(x, x[:, 1], 42, rule)
        np.testing.assert_array_equal(np.bincount(labels), [3] * 4)
    np.testing.assert_array_equal(np.sort(closest_pairs(z).ravel()), np.arange(12))


def test_balanced_nested_selection():
    families = np.repeat(np.arange(19), [300] * 6 + [50] * 10 + [200] * 3)
    for seed in (41, 48):
        small = subset(families, 100, seed)[0]
        large = subset(families, 400, seed)[0]
        assert len(set(small)) == 100 and set(small) < set(large)


def test_four_mode_probabilities():
    assert check() < 1.0e-10
    for rule, value in [("cycle", 1.0), ("balanced", 0.14065934065934), ("block", 0.5625)]:
        w, _, ideal, _, _ = design(16, 4, rule)
        np.testing.assert_allclose(w.sum(1), 1.0)
        assert ideal.mean() == pytest.approx(value)


def test_diffusion_first_family():
    _, means = summary(1, 1, 64)
    assert round(means["cyclic"]["kernel"], 2) == 3.50
    assert round(means["random"]["kernel"], 2) == 7.65
    assert round(means["repeat"]["kernel"], 2) == 2.32


def test_readme_diffusion_means():
    """Compare every displayed percentage with the 20-family experiment."""
    rows = {
        "Contiguous runs": "runs",
        "Balanced random": "random",
        "Block permutation": "block",
        "Cyclic": "cyclic",
        "Hadamard mixture": "mixed",
        "Skewed mixture": "skew",
        "All four sources at 16 sites": "repeat",
    }
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    _, means = summary()
    for label, key_name in rows.items():
        values = means[key_name]
        fields = [
            f"{values[key]:.2f}%" if key in values else "-"
            for key in ("nearest", "kernel", "trend")
        ]
        assert f"| {label} | {' | '.join(fields)} |" in readme
