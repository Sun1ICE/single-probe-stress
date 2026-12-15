"""Affine and random Fourier baselines with an exactly linear load dependence."""

import argparse
from itertools import chain
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from torch import nn

from .mechanics import von_mises
from .train import VALIDATION_WEIGHTS, write_json
from .training_data import batches


def features(x, q, omega):
    """Apply the spatial feature map and tensor it with the two line-load components."""
    x = x / np.sqrt(108.0)
    columns = [np.ones((len(x), 1)), x]
    if omega.shape[1]:
        phase = x @ omega
        columns.extend(
            [np.cos(phase) / np.sqrt(omega.shape[1]), np.sin(phase) / np.sqrt(omega.shape[1])]
        )
    psi = np.concatenate(columns, axis=1)
    return (psi[:, :, None] * (q[:, None, :] / 15.0)).reshape(len(x), -1)


class Ridge(nn.Module):
    def __init__(self, name):
        super().__init__()
        rank = {"affine": 0, "fourier": 256}[name]
        self.register_buffer("omega", torch.zeros((108, rank), dtype=torch.float64))
        self.register_buffer("weights", torch.zeros((218 + 4 * rank, 3), dtype=torch.float64))

    def forward(self, b):
        x = b["x"].double() / np.sqrt(108.0)
        columns = [torch.ones_like(x[:, :1]), x]
        if self.omega.shape[1]:
            phase = x @ self.omega
            scale = np.sqrt(self.omega.shape[1])
            columns.extend([phase.cos() / scale, phase.sin() / scale])
        psi = torch.cat(columns, dim=1)
        design = (psi.unsqueeze(-1) * b["force"].double().unsqueeze(1) / 15).flatten(1)
        return design @ self.weights


def fit(training, validation, scaler, omega):
    """Accumulate normal equations per batch and select a penalty on oblique labels."""

    def design(b):
        x = ((b["x"].double() - scaler.mean) / scaler.std).clamp(-12, 12).numpy()
        return features(x, b["force"].double().numpy(), omega)

    cov = xy = 0.0
    count = 0
    for b in chain.from_iterable(training):
        weight = np.sqrt(1 + b["hole"].double().numpy() + b["corner"].double().numpy())[:, None]
        x = design(b) * weight
        y = b["stress"].double().numpy() * weight
        cov += x.T @ x
        xy += x.T @ y
        count += len(x)
    grid = 10.0 ** np.arange(-12, 0)
    W = np.stack(
        [solve(cov / count + lam * np.eye(len(xy)), xy / count, assume_a="pos") for lam in grid],
        axis=2,
    )
    scores = np.zeros(len(grid))
    for name, w in VALIDATION_WEIGHTS.items():
        full = rim = 0.0
        n = n_rim = 0
        for b in validation[name]:
            x = design(b)
            predicted = (x @ W.reshape(len(xy), -1)).reshape(len(x), 3, -1).transpose(0, 2, 1)
            errors = (von_mises(predicted) - b["y"].numpy()[:, None]) ** 2
            mask = b["hole"].numpy().astype(bool)
            full += errors.sum(0)
            rim += errors[mask].sum(0)
            n += len(errors)
            n_rim += mask.sum()
        scores += w * (np.sqrt(full / n) + 0.5 * np.sqrt(rim / n_rim))
    best = int(scores.argmin())
    return W[:, :, best].copy(), [
        {"penalty": float(lam), "score": float(v), "selected": i == best}
        for i, (lam, v) in enumerate(zip(grid, scores, strict=True))
    ]


def train_ridge(data, out, name="affine", seed=41):
    out.mkdir(parents=True, exist_ok=False)
    training, val, scaler, observations = batches(
        data, "linear_geo", "oblique", "cst", None, 41, 50, True
    )
    rank = {"affine": 0, "fourier": 256}[name]
    omega = np.random.default_rng(seed).normal(size=(108, rank))
    weights, history = fit(training, val, scaler, omega)
    selected = next(r for r in history if r["selected"])
    config = {"model": name, "seed": seed, "target": "cst", "train_count": len(observations)}
    state = {"omega": torch.from_numpy(omega), "weights": torch.from_numpy(weights)}
    torch.save(
        {"config": config, "record": selected, "state": state, "mu": scaler.mean, "sd": scaler.std},
        out / "model.pt",
    )
    write_json(out / "history.json", history)
    print(f"Selected penalty {selected['penalty']:.0e}   validation {selected['score']:.5f} MPa")
    return history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--model", choices=("affine", "fourier"), default="affine")
    p.add_argument("--seed", type=int, default=41)
    args = p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2, user_api="blas"):
        train_ridge(args.data, args.out, args.model, args.seed)


if __name__ == "__main__":
    main()
