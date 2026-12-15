"""Feature extraction and batching for variable-size plate graphs."""

from dataclasses import dataclass

import numpy as np
import torch

from .encoding import encode
from .geometry import frame, norm, rotate_tensor
from .mechanics import von_mises

NODE_ONLY = {
    "lno_radial",
    "lno_odd",
    "affine",
    "fourier",
    "linear_geo",
    "geo_lno",
    "deeponet",
    "linear_deep",
    "odd",
    "basis",
    "projodd",
    "matrix4",
    "free94",
}
INDICES = {"src", "dst", "bo_tri", "bo_nb"}


def view(c, flipped=False, model="matrix"):
    """Build an input graph without reading the force or target stress."""
    g = encode(c, flipped=flipped)
    a, b, d = c["xy"][c["tri"]].transpose(1, 0, 2)
    twice = np.abs(
        (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0])
    )
    w = np.bincount(c["tri"].ravel(), np.repeat(twice, 3))
    g.update(area=w / w.sum(), hole=c["hole"], corner=c["corner"], loaded=c["loaded"])
    if model.removeprefix("basic_") in NODE_ONLY:
        for key in ("src", "dst", "coef", "edge"):
            del g[key]
    g = {k: (v.astype(np.float32) if v.dtype.kind == "f" else v) for k, v in g.items()}
    if model == "boge":
        from .models.boge import extra

        g.update(extra(c, flipped, g))
    return g


def pack(graphs):
    """Concatenate meshes without padding and offset node and triangle indices."""
    if not graphs:
        raise ValueError("A batch must contain at least one plate")
    counts = np.asarray([len(g["x"]) for g in graphs], dtype=np.int64)
    starts = counts.cumsum() - counts
    batch = {
        "ng": len(counts),
        "nmax": int(counts.max()),
        "gid": torch.from_numpy(np.repeat(np.arange(len(counts), dtype=np.int64), counts)),
        "counts": torch.from_numpy(counts.astype(np.float32)),
    }
    for key in graphs[0]:
        if key in INDICES:
            offsets = starts
            if key == "bo_nb":
                triangles = np.array([len(g[key]) for g in graphs])
                offsets = triangles.cumsum() - triangles
            a = np.concatenate([g[key] + off for g, off in zip(graphs, offsets, strict=True)])
        else:
            a = np.concatenate([g[key] for g in graphs])
        batch[key] = torch.from_numpy(
            np.ascontiguousarray(a, dtype=np.int64 if key in INDICES else np.float32)
        )
    return batch


@dataclass(frozen=True)
class Scaling:
    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def fit(cls, batches):
        """Pool every selected training node in each of the two endpoint views."""
        total = np.zeros(108)
        squares = np.zeros(108)
        n = 0
        for b in batches:
            x = b["x"].numpy().astype(np.float64)
            total += x.sum(0)
            squares += (x * x).sum(0)
            n += len(x)
        if n == 0:
            raise ValueError("No training nodes")
        mean = total / n
        std = np.sqrt(np.maximum(0.02**2, squares / n - mean**2))
        return cls(torch.from_numpy(mean), torch.from_numpy(std))

    def apply(self, b):
        """Return a new batch. Only node features undergo standardization."""
        return dict(b, x=((b["x"] - self.mean.to(b["x"])) / self.std.to(b["x"])).clamp(-12, 12))


def on_device(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def label(c, code=None, target="cst"):
    """Return exactly one local action and its global signed stress per training plate."""
    from . import cst, quadratic

    v = c["vertices"]
    Q = frame(v)
    length = norm(v[2] - v[1])
    if target == "four":
        from .tractions import linear_modes

        if code not in (0, 1, 2, 3):
            raise ValueError("The four-mode law needs an assigned coordinate")
        local = linear_modes(c)[0][:, :, code]
        return 14 * np.eye(4)[code], rotate_tensor(local, Q.T)
    if code is None:
        F = c["force"]
        q = F @ Q / length
    else:
        q = 14 * np.eye(2)[code]
        F = length * (Q @ q)
    if target == "cst":
        y = cst.solve(c, F[None, :])[0]
    elif target in ("p1", "q1", "q2"):
        level = {"p1": 0, "q1": 1, "q2": 2}[target]
        y = quadratic.stress(c["xy"], c["tri"], v, F[None, :], level=level, linear=target == "p1")[
            0
        ]
    else:
        raise ValueError(f"Unknown stress target {target}")
    return q, y[:, :, 0]


def supervised_view(c, flipped, model, action, global_stress):
    """Changing the endpoint order is a coordinate change of one physical observation."""
    g = view(c, flipped, model)
    q = np.array(action, copy=True)
    if flipped:
        q[1:3] *= -1
    Q = frame(c["vertices"][::-1] if flipped else c["vertices"])
    g.update(
        force=np.broadcast_to(q, (len(g["x"]), len(q))),
        stress=rotate_tensor(global_stress, Q),
        y=von_mises(global_stress),
    )
    return g
