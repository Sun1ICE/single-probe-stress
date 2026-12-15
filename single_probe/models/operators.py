"""Two direct-load operator baselines for variable perforated domains.

Only geometry and the two components of a spatially uniform traction are
read. Both models predict local (xx, yy, xy) stresses in MPa. There is no
auxiliary load, stress response matrix, test-time fitting, or mesh padding.

DeepONet: Lu et al., 2021, https://doi.org/10.1038/s42256-021-00302-5 .
The branch sensors reduce to two values for a uniform line load. The trunk
receives the 108 geometry-conditioned query features (including position)
instead of coordinates alone, to accommodate changing domains.

GeoOperator: adapted low-rank neural operator, Kovachki et al., 2023, Sec.
4.2, https://jmlr.org/papers/volume24/21-1524/21-1524.pdf . Factors depend
on the geometry descriptors at the integration and query nodes. The factors
are shared across layers, with separate value projections and mixing maps
per layer. Quadrature uses normalized lumped material areas. This is a
geometry-conditioned LNO implementation, not a GINO or Geo-FNO replica.
"""

import torch
from torch import nn


def _sum_per_plate(v, b):
    # Keep the sum in fp32 even under autocast. Batches may contain meshes
    # with unequal node counts in arbitrary node order.
    v = v.float()
    return v.new_zeros((b["ng"], v.shape[-1])).index_add_(0, b["gid"], v)


def _mlp(d, h, out):
    return nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, out))


class DeepONet(nn.Module):
    """Shared residual trunk and nonlinear branch, split into three outputs."""

    def __init__(self, width=128, rank=64):
        super().__init__()
        self.rank = rank
        self.branch = nn.Sequential(nn.Linear(2, 96), nn.SiLU(), _mlp(96, 96, 3 * rank))
        self.lift = _mlp(108, width, width)
        self.layers = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), _mlp(width, width, width)) for _ in range(3)
        )
        self.trunk_out = nn.Linear(width, 3 * rank)
        self.bias = nn.Parameter(torch.zeros(3))

    def forward(self, b):
        # All nodes in a plate have the same traction. Averaging simply
        # recovers the two branch values from the broadcast representation.
        f = _sum_per_plate(b["force"], b) / b["counts"].reshape(-1, 1)
        coeff = self.branch(f / 15.0).index_select(0, b["gid"])
        z = self.lift(b["x"])
        for layer in self.layers:
            z = z + layer(z)
        basis = self.trunk_out(z)
        y = (coeff * basis).reshape(-1, 3, self.rank).sum(-1, dtype=torch.float32)
        return 15.0 * (y * (self.rank**-0.5) + self.bias)


class _IntegralLayer(nn.Module):
    """Geometry-dependent separable integral plus a local residual update."""

    def __init__(self, width, rank):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.value = nn.Linear(width, rank, bias=False)
        self.update = _mlp(width + rank, 128, width)

    def forward(self, z, phi, weighted_psi, b):
        # m[g,k] = sum_{j in g} a_j psi_k(x_j) (V_k h_j).
        # At query i, phi_k(x_i) m[g(i),k] is mixed into every output
        # channel. Complexity is linear in nodes at fixed hidden rank.
        h = self.norm(z)
        moment = _sum_per_plate(weighted_psi * self.value(h), b)
        nonlocal_value = phi * moment.index_select(0, b["gid"]).to(phi.dtype)
        return z + self.update(torch.cat((h, nonlocal_value), dim=-1))


class GeoOperator(nn.Module):
    """Geometry-conditioned low-rank neural operator on irregular meshes."""

    def __init__(self, width=96, rank=64, depth=4):
        super().__init__()
        self.kernel = nn.Sequential(_mlp(108, width, 2 * rank), nn.LayerNorm(2 * rank))
        self.geometry = _mlp(108, width, width)
        self.traction = nn.Linear(2, width, bias=False)
        self.layers = nn.ModuleList(_IntegralLayer(width, rank) for _ in range(depth))
        self.head = _mlp(width, width, 3)

    def forward(self, b):
        x = b["x"]
        phi, psi = self.kernel(x).chunk(2, dim=-1)
        weighted_psi = b["area"].reshape(-1, 1).float() * psi
        z = self.geometry(x) + self.traction(b["force"] / 15.0)
        for layer in self.layers:
            z = layer(z, phi, weighted_psi, b)
        return self.head(z).float() * 15.0
