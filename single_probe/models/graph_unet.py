"""Graph U-Net adapted to direct nodal stress regression.

Reference: H. Gao & S. Ji, Graph U-Nets, ICML 2019, Sections 3.1-3.5.
https://proceedings.mlr.press/v97/gao19a.html

Two normalized-projection gPools with sigmoid gates, induced two-hop
connectivity, gUnpool by the saved indices, additive skips, A+2I GCN
normalization. Task-specific choices are the shared 108 geometric inputs,
explicit body-frame load, two 1/2 ratios, binary augmented links, residual
pointwise/GCN blocks and a 3-channel regression head. No PyG dependency.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _layout(b, dtype):
    """One independently padded adjacency per plate. Nodes are packed by gid."""
    counts = b["counts"].long()
    nmax = b.get("nmax")
    if nmax is None:
        nmax = int(counts.max())
    width = (nmax + 15) // 16 * 16
    gid, src, dst = b["gid"], b["src"], b["dst"]
    offset = counts.cumsum(0) - counts
    local = torch.arange(len(gid), device=gid.device) - offset.index_select(0, gid)
    flat = gid * width + local
    indices = flat.index_select(0, dst) * width + local.index_select(0, src)
    adj = torch.zeros((b["ng"], width, width), device=gid.device, dtype=dtype)
    adj.view(-1).scatter_(0, indices, 1.0)
    adj.diagonal(dim1=1, dim2=2).fill_(2.0)
    return flat, counts, adj


def _invsqrt(adj):
    return adj.sum(2, keepdim=True, dtype=torch.float32).rsqrt().to(adj.dtype)


class _GCN(nn.Module):
    """Pointwise channel plus symmetric normalized graph convolution."""

    def __init__(self, h):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.mix = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, h))

    def forward(self, x, adj, d, up=None):
        z = self.norm(x if up is None else x + up)
        msg = torch.bmm(adj, z * d) * d
        return x + self.mix(torch.cat((z, msg), dim=-1))


class _Pool(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.p = nn.Parameter(torch.randn(h) / h**0.5)

    def forward(self, x, adj, counts):
        _, width, channels = x.shape
        axis = torch.arange(width, device=x.device)
        valid = axis[None, :] < counts[:, None]
        scores = (x * F.normalize(self.p, dim=0)).sum(-1)
        values, idx = scores.masked_fill(~valid, -torch.inf).topk(width // 2, dim=1)
        reduced = (counts + 1) // 2
        keep = axis[None, : width // 2] < reduced[:, None]
        # Each plate retains ceil(n/2) real nodes. Extra slots are padding.
        gate = (values.sigmoid() * keep).to(x.dtype)
        pool = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, channels)) * gate.unsqueeze(-1)
        # For symmetric A, (A^2)[S,S] = A[S,:] A[S,:]^T. Compute only
        # retained rows. Self-links ensure this includes all 1-hop links.
        rows = adj.gather(1, idx.unsqueeze(-1).expand(-1, -1, width))
        rows.mul_(keep.unsqueeze(-1))
        coarse = torch.bmm(rows, rows.transpose(1, 2)).gt_(0)
        coarse.diagonal(dim1=1, dim2=2).fill_(2.0)
        return pool, coarse, reduced, (idx, keep)


def _unpool(x, mapping, skip):
    idx, keep = mapping
    src = (x * keep.unsqueeze(-1)).to(skip.dtype)
    return torch.zeros_like(skip).scatter(1, idx.unsqueeze(-1).expand_as(src), src)


class GraphUNet(nn.Module):
    """Input is a packed batch. Output is [N,3] body-frame stress in MPa."""

    def __init__(self, h=96):
        super().__init__()
        self.geom = nn.Sequential(nn.Linear(108, h), nn.SiLU(), nn.Linear(h, h))
        self.force = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, h))
        self.conv = nn.ModuleList(_GCN(h) for _ in range(5))
        self.pool = nn.ModuleList(_Pool(h) for _ in range(2))
        self.head = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 3))

    def forward(self, b):
        x = self.geom(b["x"]) + self.force(b["force"] / 15.0)
        flat, counts, adj = _layout(b, x.dtype)
        ng, width, _ = adj.shape
        x = x.new_zeros(ng * width, x.size(-1)).index_copy_(0, flat, x).view(ng, width, -1)
        saved = []
        for layer, pool in zip(self.conv, self.pool):
            d = _invsqrt(adj)
            skip = layer(x, adj, d)
            x, lower, counts, mapping = pool(skip, adj, counts)
            saved.append((skip, adj, d, mapping))
            adj = lower
        x = self.conv[2](x, adj, _invsqrt(adj))
        for k in (3, 4):
            skip, adj, d, mapping = saved.pop()
            x = self.conv[k](skip, adj, d, _unpool(x, mapping, skip))
        x = x.flatten(0, 1).index_select(0, flat)
        return self.head(x).float() * 15.0
