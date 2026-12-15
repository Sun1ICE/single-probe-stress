"""Boundary-oriented graph embedding for the perforated-plate comparison.

Based on Fu et al., JCDE 10 (2023), 1026-1046, doi:10.1093/jcde/qwad025,
sections 2 and 4.2 (three layers, l_e=0). Each graph vertex is a triangle.
It receives messages from its edge neighbours and every boundary triangle of
the same plate. The latter include the holes and the prescribed boundaries.

Task adaptations: use the shared plate descriptors and distributed in-plane
load, residual GEN-style layers with separate local and boundary softmax
reductions, and three stress components in MPa followed by incident-element
averaging. This is a PyTorch implementation for this dataset, with no PyG
dependency and no borrowed model weights.
"""

import numpy as np
import torch
from torch import nn


def extra(c, flip, g):
    """Geometry cache. g['x'] is *before* standardization and already flipped.

    For batching, offset bo_tri by preceding node counts, bo_nb by preceding
    triangle counts. Missing neighbours are self-padded and masked in forward.
    Neither the force nor a stress label is cached here.
    """
    xy = g["x"][:, :2].astype(np.float64, copy=False)  # body coordinates /100
    tri = np.asarray(c["tri"], dtype=np.int64)
    # Give the edge slots a reproducible order under node and element relabeling.
    p = xy[tri]
    tri = np.take_along_axis(tri, np.lexsort((p[..., 1], p[..., 0]), axis=1), axis=1)
    p = xy[tri]
    cen = p.mean(1)
    other = tri[:, [1, 2, 0]]
    a = np.minimum(tri, other)
    b = np.maximum(tri, other)
    keys = (a * len(xy) + b).ravel()
    order = keys.argsort()
    pairs = np.flatnonzero(np.diff(keys[order]) == 0)
    left, right = order[pairs], order[pairs + 1]
    nb = np.repeat(np.arange(len(tri), dtype=np.int64), 3)
    nb[left], nb[right] = right // 3, left // 3
    nb = nb.reshape(-1, 3)
    rim = nb == np.arange(len(tri))[:, None]
    edge = xy[other] - p
    length = np.linalg.norm(edge, axis=2)
    normal = edge[..., ::-1] * [1.0, -1.0] / length[..., None]
    signed = ((p - cen[:, None, :]) * normal).sum(2)
    normal *= np.sign(signed)[..., None]  # outward from the element
    # Boundary state distinguishes free outside edges, holes, clamps and loads.
    edges = np.stack(
        (
            normal[..., 0],
            normal[..., 1],
            abs(signed) / 0.04,
            length / 0.1,
            rim,
            rim & c["hole"][a] & c["hole"][b],
            rim & c["fixed"][a] & c["fixed"][b],
            rim & c["loaded"][a] & c["loaded"][b],
        ),
        axis=2,
    )
    loaded = c["loaded"][tri]
    k = loaded.sum(1)
    location = ((p - cen[:, None]) * loaded[..., None]).sum(1) / np.maximum(k, 1)[:, None]
    # Multiply the line force /15 by this factor at runtime to recover the
    # sum of forces at these loaded nodes /150 N. Zero for interior triangles.
    ell = np.linalg.norm(c["vertices"][2] - c["vertices"][1])
    fraction = k * ell / (10 * c["loaded"].sum())
    geom = np.column_stack(
        [cen, location / 0.1, rim.any(1) | (k > 0), fraction, edges.reshape(-1, 24)]
    )
    return {"bo_tri": tri, "bo_nb": nb, "bo_geom": geom.astype(np.float32)}


def _boundary_reduce(messages, weights, gid, ng, boundary):
    """All-boundary-to-all softmax with source-only logits, in linear memory.

    Every receiver in a plate sees the same set of boundary sources. Grouping
    these sums before the broadcast is exactly equivalent to forming the dense
    links, including boundary-to-boundary links. Accumulate in float32.
    """
    w = weights * boundary
    pair = torch.cat((messages * w, w), 1)
    grouped = pair.new_zeros((ng, pair.shape[1])).index_add_(0, gid, pair)
    num, den = grouped.chunk(2, 1)
    return (num / den.clamp_min(1.0e-8)).index_select(0, gid)


class _GraphLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(96)
        self.project = nn.Linear(96, 64)
        self.temperature = nn.Parameter(torch.ones(64))
        self.update = nn.Sequential(nn.Linear(160, 128), nn.SiLU(), nn.Linear(128, 96))

    def forward(self, h, nb, valid, gid, ng, boundary):
        z = self.norm(h)
        m = torch.relu(self.project(z)).float() + 1.0e-6
        w = torch.exp((m * self.temperature).clamp(-12.0, 12.0))
        local, global_ = m.chunk(2, 1)
        lw, gw = w.chunk(2, 1)
        broad = _boundary_reduce(global_, gw, gid, ng, boundary)
        # Two separate reductions let the few local neighbours retain influence
        # even for plates containing many boundary elements.
        pair = torch.cat((local * lw, lw), 1)
        linked = pair.index_select(0, nb).reshape(-1, 3, 64)
        num, den = (linked * valid).sum(1).chunk(2, 1)
        near = num / den.clamp_min(1.0e-8)
        return h + self.update(torch.cat((z, near, broad), 1))


class BOGEGNN(nn.Module):
    """One prediction per mesh node, ordered (xx, yy, xy) in the body frame."""

    def __init__(self):
        super().__init__()
        self.node = nn.Sequential(nn.Linear(112, 96), nn.SiLU(), nn.Linear(96, 64))
        self.element = nn.Sequential(nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 96))
        self.layers = nn.ModuleList(_GraphLayer() for _ in range(3))
        self.readout = nn.Sequential(
            nn.Linear(96, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 3)
        )

    def forward(self, b):
        tri = b["bo_tri"]
        inc = tri.reshape(-1)
        nb = b["bo_nb"].reshape(-1)
        g = b["bo_geom"].float()
        gid = b["gid"].index_select(0, tri[:, 0])
        f = b["force"] / 15.0
        x = self.node(torch.cat((b["x"], f, f * b["loaded"].reshape(-1, 1)), 1))
        lifted = x.index_select(0, inc).reshape(-1, 3, 64).mean(1)
        loads = f.index_select(0, tri[:, 0]) * g[:, 5:6]
        h = self.element(torch.cat((lifted, g, loads), 1))
        valid = (1.0 - g[:, 10::8]).unsqueeze(-1)
        for layer in self.layers:
            h = layer(h, nb, valid, gid, b["ng"], g[:, 4:5])
        # The archive's CST labels use the unweighted mean over incident elements.
        s = self.readout(h).float() * 15.0
        with_count = torch.cat((s, torch.ones_like(s[:, :1])), 1)
        sums = s.new_zeros((len(f), 4)).index_add_(0, inc, with_count.repeat_interleave(3, 0))
        return sums[:, :3] / sums[:, 3:]
