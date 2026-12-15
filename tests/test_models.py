"""Check the neural and ridge baselines on CPU, including all load readouts."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from single_probe.graphs import Scaling, label, pack, supervised_view, view
from single_probe.models import FACTORIES, LINEAR, make
from single_probe.predict import Predictor
from single_probe.ridge import Ridge, features
from single_probe.train import gains, inputs, loss, schedule


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_published_models_have_factories():
    from single_probe.weights import catalog

    assert {row.model for row in catalog()} == set(FACTORIES) | {"affine", "fourier"}
    for row in catalog():
        assert (row.model == "matrix4") == (row.target == "four")


@pytest.mark.parametrize("name", [s for s in FACTORIES if s.startswith("basic_")])
def test_basic_models_ignore_contour_inputs(name, plate):
    net = make(name).eval()
    b = pack([view(plate, False, name)])
    b["force"] = torch.ones(len(b["x"]), 2)
    changed = b["x"].clone()
    changed[:, 61:] += 1.0
    with torch.inference_mode():
        torch.testing.assert_close(net(b), net(dict(b, x=changed)), atol=0, rtol=0)
        assert net.mask.sum().item() == 61


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_forward_and_backward(name, plate):
    torch.manual_seed(7)
    net = make(name)
    four = name == "matrix4"
    q, s = label(plate, 2 if four else None, "four" if four else "cst")
    b = pack([supervised_view(plate, flip, name, q, s) for flip in (False, True)])
    b = Scaling.fit([b]).apply(b)
    data = inputs(b)
    assert not ({"y", "stress"} & set(data))
    y = net(data)
    assert y.shape == (16, 3) and torch.isfinite(y).all()
    cost = loss(y, b)
    cost.backward()
    assert torch.isfinite(cost)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    if name in LINEAR:
        with torch.no_grad():
            force = data["force"]
            u = torch.zeros_like(force)
            u[:, 0] = 7.0
            a = net(dict(data, force=u))
            b2 = net(dict(data, force=force - u))
            torch.testing.assert_close(y, a + b2, rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(net(dict(data, force=-force)), -y, rtol=2e-5, atol=2e-5)


def test_learning_protocol():
    assert sum(p.numel() for p in make("linear_geo").parameters()) == 210118
    assert sum(p.numel() for p in make("matrix4").parameters()) == 210700
    steps = list(schedule(58, 9280, 41))
    assert len(steps) == 9280
    for i in range(160):
        assert sorted(steps[i * 58 : i * 58 + 58]) == [(j, 1 - i % 2) for j in range(58)]
    for kind in ("sign", "scale"):
        g = gains(kind, 41, 11, 160)
        assert torch.all(g[::2] + g[1::2] == 0.0)
        assert len(torch.unique(g[:, 0])) == (2 if kind == "sign" else 8)


def test_paired_rules_have_the_same_initial_parameters():
    states = []
    for name in ("odd", "basis", "projodd"):
        torch.manual_seed(43)
        states.append(make(name).state_dict())
    for key, value in states[0].items():
        assert torch.equal(value, states[1][key]) and torch.equal(value, states[2][key])


@pytest.mark.parametrize("name", ["matrix", "linear_geo", "linear_deep", "linear_mgn", "matrix4"])
def test_checkpoint_views_and_batch_independence(plate, tmp_path, name):
    net = make(name)
    raw = pack([view(plate, flip, name) for flip in (False, True)])
    scale = Scaling.fit([raw])
    checkpoint = tmp_path / "fit.pt"
    torch.save(
        {"config": {"model": name}, "state": net.state_dict(), "mu": scale.mean, "sd": scale.std},
        checkpoint,
    )
    m = Predictor(checkpoint)
    q = np.ones((2, m.modes))
    q[0, 0] = -2.1
    single = m.predict([plate], q)
    A = m.operator([plate])
    np.testing.assert_allclose(single, (A @ q.T).transpose(0, 2, 1), rtol=1.0e-4, atol=2.0e-6)
    paired = m.predict([plate, plate], np.stack([q, -q]))
    np.testing.assert_allclose(paired[: len(single)], single, rtol=1.0e-4, atol=2.0e-6)
    np.testing.assert_allclose(paired[len(single) :], -single, rtol=1.0e-4, atol=2.0e-6)
    reversed_plate = dict(plate, vertices=plate["vertices"][::-1])
    reversed_query = q * [1, -1, -1, 1] if m.modes == 4 else q
    np.testing.assert_allclose(
        m.predict([reversed_plate], reversed_query), single, rtol=1.0e-5, atol=2.0e-6
    )


@pytest.mark.parametrize("model", ["affine", "fourier"])
def test_ridge_map(model):
    rng = np.random.default_rng(44)
    estimator = Ridge(model)
    omega = rng.normal(size=estimator.omega.shape)
    W = rng.normal(size=estimator.weights.shape)
    estimator.omega.copy_(torch.from_numpy(omega))
    estimator.weights.copy_(torch.from_numpy(W))
    x = rng.normal(size=(11, 108))
    q = rng.normal(size=(11, 2))
    y = estimator({"x": torch.from_numpy(x), "force": torch.from_numpy(q)})
    np.testing.assert_allclose(y.numpy(), features(x, q, omega) @ W, atol=1e-12)
