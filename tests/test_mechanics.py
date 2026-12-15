"""Test mesh topology, feature invariance and stress selection independent of training."""

import numpy as np
import pytest

from single_probe import cst, quadratic
from single_probe.encoding import encode
from single_probe.geometry import frame, rotate_tensor
from single_probe.mechanics import critical, decision, upper_bound, von_mises
from single_probe.mesh import from_mesh
from single_probe.tractions import linear_modes, patch_modes


def test_feature_layout_without_targets(plate):
    g = encode(plate)
    assert g["x"].shape == (8, 108) and g["edge"].shape == (32, 16)
    assert np.isfinite(g["x"]).all()
    np.testing.assert_array_equal(g["x"][:, 60], plate["hole"])
    reversed_ring = [np.roll(plate["loops"][0][::-1], 2)]
    changed = dict(plate, force=np.zeros(2), loops=reversed_ring, stress=np.full((8, 3), np.nan))
    np.testing.assert_allclose(encode(changed)["x"], g["x"], atol=1e-12)
    np.testing.assert_array_equal(encode(plate, kind="mask")["x"][:, 61:], 0.0)
    assert len(plate["loops"]) == 1


def test_node_relabeling_and_element_winding(plate):
    perm = np.random.default_rng(8).permutation(len(plate["xy"]))
    tri = np.argsort(perm)[plate["tri"]][:, ::-1]
    c = from_mesh(plate["xy"][perm], tri, plate["vertices"])
    np.testing.assert_allclose(encode(c)["x"], encode(plate)["x"][perm], atol=1e-10)
    F = [[1000.0, -1200.0]]
    np.testing.assert_allclose(cst.solve(c, F)[0], cst.solve(plate, F)[0][perm], atol=1e-9)


def test_invalid_connectivity(plate):
    for tri in (plate["tri"] + 1, np.vstack([plate["tri"], plate["tri"][0]]), plate["tri"][:1]):
        with pytest.raises(ValueError):
            from_mesh(plate["xy"], tri, plate["vertices"])


def test_physical_shear_and_frame_averaging(plate):
    Q = frame(plate["vertices"])
    F = frame(plate["vertices"][::-1])
    np.testing.assert_allclose(F, Q * [1, -1])
    stress = np.array([[4.0, -3.0, 7.0], [0.0, 0.0, 1.0]])
    assert von_mises(stress)[1] == pytest.approx(np.sqrt(3.0))
    local = rotate_tensor(stress, F)
    np.testing.assert_allclose(rotate_tensor(local, F.T), stress, atol=1e-12)
    np.testing.assert_allclose(von_mises(local), von_mises(stress))


def test_cst_superposition_and_balance(plate):
    loads = np.array([[2000.0, 0.0], [0.0, 2000.0], [1300.0, -1100.0]])
    y, _, residual = cst.solve(plate, loads)
    assert residual.max() < 1.0e-7
    np.testing.assert_allclose(y[:, :, 2], y[:, :, :2] @ [0.65, -0.55], atol=1.0e-10)


def test_quadratic_patch_and_traction_resultants(plate):
    assert np.max(quadratic.check()) < 1.0e-9
    v, x, t = plate["vertices"], plate["xy"], plate["tri"]
    Q = frame(v)
    forces = Q.T * 14 * np.linalg.norm(v[2] - v[1])
    for linear in (True, False):
        if linear:
            modes, _, checks = linear_modes(plate, check=True)
        else:
            modes, checks = patch_modes(x, t, v, level=1, check=True)
            modes = modes.reshape(len(x), 3, 4)
        assert checks[-1] < 1.0e-10
        direct = quadratic.stress(x, t, v, forces, level=0 if linear else 1, linear=linear)[0]
        local = rotate_tensor(direct.transpose(0, 2, 1), Q).transpose(0, 2, 1)
        np.testing.assert_allclose(modes[:, :, :2], local, rtol=1e-9, atol=1e-9)


def test_continuous_peak_and_conditional_bound():
    rng = np.random.default_rng(41)
    ref = rng.normal(size=(7, 3, 2))
    rim = np.array([True, True, False, True, False, True, True])
    peak = critical(ref, rim, 1.0)
    theta = np.linspace(0, np.pi, 4097)
    dense = von_mises(
        (ref[rim] @ np.vstack((np.cos(theta), np.sin(theta)))).transpose(0, 2, 1)
    ).max()
    assert peak.stress == pytest.approx(dense, rel=1e-6)
    for scale in (0.0, 0.001, 0.1, 1.0):
        pred = ref + scale * rng.normal(size=ref.shape)
        e = von_mises((ref - pred).transpose(0, 2, 1))
        bounds = upper_bound(pred, rim, e, 1.0)
        score = decision(pred, ref, rim, 1.0)
        assert score["loss_pct"] <= bounds["refined_pct"] + 1.0e-10
        assert bounds["refined_pct"] <= bounds["upper_pct"]
        assert not bounds["certified"] or score["same_node"]
