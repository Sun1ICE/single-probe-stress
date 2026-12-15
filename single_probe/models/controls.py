"""Matched readout, endpoint and geometry interventions. No reference data."""

import torch
from torch import nn

from .graphs import Direct, Matrix, MeshGraphNets, stress
from .operators import DeepONet, GeoOperator


class Basic(nn.Module):
    """Retain the first 61 standardized node channels for the geometry ablation."""

    def __init__(self, factory):
        super().__init__()
        self.model = factory()
        self.register_buffer("mask", torch.arange(108) < 61)

    def forward(self, b):
        return self.model(dict(b, x=b["x"] * self.mask))


class Late(Direct):
    """A nonlinear load decoder on load-free message passing."""

    def forward(self, b):
        p = self.plate(b["x"][:, :48])
        z = self.void(b["x"][:, 48:])
        x = p + z + self.mix(p * z)
        gate = self.edge(b["edge"]) * b["coef"]
        for block in self.blocks:
            x = block(x, b["src"], b["dst"], gate)
        head = self.readout[0](x) + self.force(b["force"] / 15)
        return self.readout[2](self.readout[1](head)).float() * 15


class Radial(Direct):
    """Positive homogeneity without enforcing additivity."""

    def forward(self, b):
        r = b["force"].norm(dim=-1, keepdim=True)
        return super().forward(dict(b, force=15 * b["force"] / r.clamp_min(1.0e-10))) * (r / 15.0)


class OddRadial(Direct):
    """Exact signed homogeneity. Still admits nonlinear angular effects."""

    def forward(self, b):
        r = b["force"].norm(dim=-1, keepdim=True)
        u = 15 * b["force"] / r.clamp_min(1.0e-10)
        a = super().forward(dict(b, force=u))
        c = super().forward(dict(b, force=-u))
        return (a - c) * (r / 30.0)


class LinearDeep(DeepONet):
    # Same widths as the nonlinear branch, no branch activations or offsets.
    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(2, 96, bias=False),
            nn.Linear(96, 96, bias=False),
            nn.Linear(96, 3 * self.rank, bias=False),
        )
        del self.bias
        self.register_buffer("bias", torch.zeros(3))


class LinearGeo(GeoOperator):
    """Four integral layers followed by a geometry-only 3-by-2 response matrix."""

    def __init__(self):
        super().__init__()
        del self.traction
        self.head[-1] = nn.Linear(self.head[-1].in_features, 6)

    def forward(self, b):
        x = b["x"]
        phi, psi = self.kernel(x).chunk(2, dim=-1)
        w = b["area"].reshape(-1, 1).float() * psi
        z = self.geometry(x)
        for layer in self.layers:
            z = layer(z, phi, w, b)
        return stress(self.head(z).float().view(-1, 3, 2), b["force"])


class LinearMGN(MeshGraphNets):
    def __init__(self):
        super().__init__()
        self.node[0] = nn.Linear(108, 96)
        self.head[-1] = nn.Linear(96, 6)

    def forward(self, b):
        x = self.node(b["x"])
        e = self.edge(b["edge"])
        for layer in self.layers:
            x, e = layer(x, e, b["src"], b["dst"])
        return stress(self.head(x).float().view(-1, 3, 2), b["force"])


class Reduced(Matrix):
    def __init__(self, keep):
        super().__init__()
        mask = torch.zeros(108)
        mask[:61] = 1.0
        if keep == "local":
            mask[61:68] = 1.0  # 7 boundary turn and normal channels
            mask[81:83] = 1.0  # 2 functions of exact nearest segment distance
        if keep == "centroid":
            mask[61:83] = 1.0  # local + 13 pooled area/centroid channels
        self.register_buffer("feature_mask", mask)

    def forward(self, b):
        return super().forward(dict(b, x=b["x"] * self.feature_mask))


MODES = ["odd", "basis", "projodd"]


class Paired(GeoOperator):
    """No added parameters. Three two-component forcing rules on a shared function class."""

    def __init__(self, rule):
        super().__init__()
        assert rule in MODES
        self.rule = rule

    def forward(self, b):
        q = b["force"]

        def raw(u):
            return GeoOperator.forward(self, dict(b, force=u))

        def signed(u):
            return 0.5 * (raw(u) - raw(-u))

        if self.rule == "odd":
            m = q.norm(dim=1, keepdim=True)
            return signed(15.0 * q / m.clamp_min(1.0e-10)) * (m / 15.0)
        else:
            zero = torch.zeros_like(q[:, :1])
            level = zero + 15.0
            fun = raw if self.rule == "basis" else signed
            f1 = fun(torch.cat((level, zero), 1))
            f2 = fun(torch.cat((zero, level), 1))
            return (f1 * q[:, :1] + f2 * q[:, 1:]) / 15.0


class Matrix4(LinearGeo):
    """Two uniform and two linearly varying traction columns."""

    def __init__(self):
        super().__init__()
        self.head[-1] = nn.Linear(self.head[-1].in_features, 12)

    def coefficients(self, b):
        x = b["x"]
        phi, psi = self.kernel(x).chunk(2, dim=-1)
        w = psi * b["area"].reshape(-1, 1).float()
        z = self.geometry(x)
        for layer in self.layers:
            z = layer(z, phi, w, b)
        return self.head(z).float().reshape(-1, 3, 4)

    def forward(self, b):
        return (self.coefficients(b) * b["force"].unsqueeze(1)).sum(2)


class Mask(LinearGeo):
    """Mask the two boundary counts and twelve local mesh channels after normalization."""

    def __init__(self):
        super().__init__()
        a = torch.ones(108)
        a[46:60] = 0.0
        assert a.sum() == 94
        self.register_buffer("active", a)

    def forward(self, b):
        return super().forward(dict(b, x=b["x"] * self.active))


class GeoScale(GeoOperator):
    def __init__(self, odd=False):
        super().__init__()
        self.odd = odd

    def forward(self, b):
        m = b["force"].norm(dim=1, keepdim=True)
        u = 15.0 * b["force"] / m.clamp_min(1.0e-10)
        y = super().forward(dict(b, force=u))
        if self.odd:
            y = 0.5 * (y - super().forward(dict(b, force=-u)))
        return y * (m / 15.0)
