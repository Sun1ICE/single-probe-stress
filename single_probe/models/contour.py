"""Plate and void encoders coupled by multiplicative modulation."""

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, h, m):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.send = nn.Linear(h, m, bias=False)
        self.mix = nn.Sequential(nn.Linear(h + m, h), nn.SiLU(), nn.Linear(h, h))

    def forward(self, x, src, dst, gates):
        z = self.norm(x)
        msg = self.send(z).index_select(0, src) * gates
        aggr = msg.new_zeros(len(x), msg.size(1)).index_add_(0, dst, msg)
        return x + self.mix(torch.cat([z, aggr], -1))


def tower(d, h):
    return nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, h))


class ContourGNN(nn.Module):
    """One material graph. Every node returns a 3 by 2 local stress response."""

    def __init__(self, dim=108, h=96, m=32, depth=5):
        super().__init__()
        # 48 outer/BC features. The second stream receives the local stencil,
        # the hole mask and either 47 panel features or 47 zeros (ablation).
        self.plate = tower(48, h)
        self.void = tower(dim - 48, h)
        self.edge = tower(16, m)
        self.mix = nn.Linear(h, h)
        self.blocks = nn.ModuleList([Block(h, m) for _ in range(depth)])
        self.readout = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 6))

    def forward(self, b):
        p = self.plate(b["x"][:, :48])
        z = self.void(b["x"][:, 48:])
        x = p + z + self.mix(p * z)
        gate = self.edge(b["edge"]) * b["coef"]
        for block in self.blocks:
            x = block(x, b["src"], b["dst"], gate)
        return self.readout(x).float().reshape(-1, 3, 2)
