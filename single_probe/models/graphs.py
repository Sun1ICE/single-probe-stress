"""MeshGraphNets and direct/matrix readouts for the common plate task."""

import torch
from torch import nn

from .contour import ContourGNN


def stress(op, f):
    return (op * f.unsqueeze(1)).sum(-1)


class Matrix(ContourGNN):
    """Apply the contour network response columns to a local line load."""

    def forward(self, b):
        return stress(super().forward(b), b["force"])


class Direct(ContourGNN):
    # Equivalent to concatenating f/15 to the first plate linear layer.
    # All geometry layers start at the same values for a given seed.
    def __init__(self):
        super().__init__()
        self.force = nn.Linear(2, 96, bias=False)
        self.readout[-1] = nn.Linear(96, 3)

    def forward(self, b):
        p = self.plate[0](b["x"][:, :48]) + self.force(b["force"] / 15.0)
        p = self.plate[2](self.plate[1](p))
        z = self.void(b["x"][:, 48:])
        x = p + z + self.mix(p * z)
        gate = self.edge(b["edge"]) * b["coef"]
        for block in self.blocks:
            x = block(x, b["src"], b["dst"], gate)
        return self.readout(x).float() * 15.0


def tower(d, h):
    return nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, h), nn.LayerNorm(h))


class MeshBlock(nn.Module):
    """GraphNet block as in MeshGraphNets, with narrower edge states.
    Split the first affine transform of [sender,receiver,edge] over inputs.
    This avoids two repeated large node projections per incident edge.
    """

    def __init__(self, h, m):
        super().__init__()
        self.pair = nn.Linear(h, 2 * m, bias=False)
        self.edge = nn.Linear(m, m)
        self.update = nn.Sequential(nn.SiLU(), nn.Linear(m, m), nn.LayerNorm(m))
        self.node = tower(h + m, h)

    def forward(self, x, e, s, d):
        left, right = self.pair(x).chunk(2, dim=1)
        de = self.update(
            self.edge(e)
            + left.contiguous().index_select(0, s)
            + right.contiguous().index_select(0, d)
        )
        agg = de.new_zeros(len(x), de.size(1)).index_add_(0, d, de)
        return x + self.node(torch.cat((x, agg), dim=1)), e + de


class MeshGraphNets(nn.Module):
    # Static stress adaptation of https://arxiv.org/abs/2010.03409.
    def __init__(self, h=96, m=32, depth=5):
        super().__init__()
        self.node = tower(110, h)
        self.edge = tower(16, m)
        self.layers = nn.ModuleList(MeshBlock(h, m) for _ in range(depth))
        self.head = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 3))

    def forward(self, b):
        x = self.node(torch.cat([b["x"], b["force"] / 15.0], -1))
        e = self.edge(b["edge"])
        for layer in self.layers:
            x, e = layer(x, e, b["src"], b["dst"])
        return self.head(x).float() * 15.0
