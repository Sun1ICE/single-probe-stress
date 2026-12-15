"""Train on one measured action per geometry and select by validation or final step."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .graphs import on_device
from .models import FACTORIES, make
from .training_data import batches

VALIDATION_WEIGHTS = {"standard": 0.4, "super": 0.4, "clearance": 0.2}


def mises(stress):
    x, y, t = stress.unbind(-1)
    return (x.square() + y.square() - x * y + 3 * t.square()).clamp_min(1.0e-18).sqrt()


def loss(pred, b):
    e = (mises(pred) - b["y"]) / 15
    delta = (pred - b["stress"]) / 15
    cost = e.square() + 0.8 * delta.square().mean(1) + 0.04 * e.abs()
    return (cost * (1 + b["hole"] + b["corner"])).mean()


def inputs(b):
    """Keep the targets outside the model call."""
    return {k: v for k, v in b.items() if k not in ("y", "stress")}


@torch.no_grad()
def validate(net, validation):
    net.eval()
    scores = {}
    for name in VALIDATION_WEIGHTS:
        totals = []
        n = 0
        for b in validation[name]:
            err = (mises(net(inputs(b))) - b["y"]).square()
            totals.append(torch.stack([err.sum(), (err * b["hole"]).sum(), b["hole"].sum()]))
            n += len(err)
        full, rim, nh = torch.stack(totals).sum(0).tolist()
        scores[name] = math.sqrt(full / n) + 0.5 * math.sqrt(rim / nh)
    score = sum(scores[k] * w for k, w in VALIDATION_WEIGHTS.items())
    if not math.isfinite(score):
        raise FloatingPointError("Validation produced a nonfinite score")
    return {"score": score, **scores}


def rate(epoch, epochs):
    """Six-block warm-up and cosine decay. Short examples use their own horizon."""
    return (
        0.002
        * min(1.0, epoch / 6)
        * (0.025 + 0.975 * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / epochs)))
    )


def schedule(n_batches, steps, seed):
    """Shuffle fixed plate batches each pass and alternate the endpoint view."""
    rng = random.Random(seed)
    order = list(range(n_batches))
    emitted = 0
    view = 1
    while emitted < steps:
        rng.shuffle(order)
        for j in order:
            if emitted == steps:
                return
            yield j, view
            emitted += 1
        view = 1 - view


def gains(kind, seed, n, blocks):
    """Pair each gain with its opposite while keeping the observation direction fixed."""
    if kind == "none":
        return None
    rng = np.random.default_rng([18337, seed])
    signs = rng.choice([-1.0, 1.0], size=n)
    step = np.arange((blocks + 1) // 2)[:, None]
    values = signs[None, :] * np.where(step % 2 == 0, 1.0, -1.0)
    if kind == "scale":
        shift = rng.integers(0, 4, n)
        values *= np.array([0.5, 1.0, 1.5, 2.0])[(step // 2 + shift[None, :]) % 4]
    return torch.tensor(values, dtype=torch.float32)


def augment(b, plate_gains):
    scale = plate_gains.index_select(0, b["gid"])
    return dict(
        b,
        force=b["force"] * scale[:, None],
        stress=b["stress"] * scale[:, None],
        y=b["y"] * abs(scale),
    )


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(args):
    if args.model == "matrix4":
        if (
            args.target != "four"
            or args.design not in ("runs", "cycle", "group", "random", "diameter")
            or not args.last
        ):
            raise ValueError("matrix4 requires --target four, a four-mode design and --last")
    elif args.target == "four" or args.design in ("group", "diameter"):
        raise ValueError("Four-mode labels and groups require --model matrix4")
    if min(args.epochs, args.batch, args.threads) < 1 or (
        args.steps_per_block is not None and args.steps_per_block < 1
    ):
        raise ValueError("Training counts must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Choose --device cpu")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    print("Computing the assigned stress fields and geometry features", flush=True)
    train_data, val, scaler, records = batches(
        args.data,
        args.model,
        args.design,
        args.target,
        args.budget,
        args.seed,
        args.batch,
        not args.last,
    )
    write_json(args.out / "observations.json", records)

    # Keep batches on the CPU unless the user requests device caching.
    def prepare(batch):
        return scaler.apply(on_device(batch, device if args.cache_device else "cpu"))

    for i, pair in enumerate(train_data):
        train_data[i] = tuple(prepare(b) for b in pair)
    for group, rows in val.items():
        val[group] = [on_device(prepare(b), device) for b in rows]
    torch.manual_seed(args.seed)
    net = make(args.model).to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.002, weight_decay=1.0e-4, fused=device.type == "cuda"
    )
    steps = args.steps_per_block if args.steps_per_block is not None else len(train_data)
    order = schedule(len(train_data), steps * args.epochs, args.seed)
    scales = gains(args.augment, args.seed, len(records), args.epochs)
    if scales is not None:
        scales = scales.to(device)
    config = {
        "model": args.model,
        "target": args.target,
        "design": args.design,
        "seed": args.seed,
        "augment": args.augment,
        "epochs": args.epochs,
        "batch": args.batch,
        "steps_per_block": steps,
        "train_count": len(records),
        "validation_count": sum(b["ng"] for rows in val.values() for b in rows),
        "selection": "last" if args.last else "validation",
        "params": sum(p.numel() for p in net.parameters()),
        "torch_version": str(torch.__version__),
        "device": args.device,
    }
    write_json(args.out / "config.json", config)
    print(
        f"Fitting {args.model} with {len(records)} observations and {steps * args.epochs} updates",
        flush=True,
    )
    history = []
    best = math.inf
    for epoch in range(1, args.epochs + 1):
        net.train()
        lr = rate(epoch, args.epochs)
        for g in optimizer.param_groups:
            g["lr"] = lr
        losses = []
        for _ in range(steps):
            j, k = next(order)
            b = on_device(train_data[j][k], device)
            if scales is not None:
                start = j * args.batch
                b = augment(b, scales[(epoch - 1) // 2, start : start + b["ng"]])
            optimizer.zero_grad(set_to_none=True)
            cost = loss(net(inputs(b)), b)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            losses.append(cost.detach())
        mean = torch.stack(losses).mean().item()
        if not math.isfinite(mean):
            raise FloatingPointError("Training produced a nonfinite loss")
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            row = {"epoch": epoch, "updates": epoch * steps, "lr": lr, "loss": mean}
            if not args.last:
                row.update(validate(net, val))
            history.append(row)
            write_json(args.out / "history.json", history)
            selected = epoch == args.epochs if args.last else row["score"] < best
            if selected:
                best = row.get("score", mean)
                checkpoint = {
                    "config": config,
                    "record": row,
                    "mu": scaler.mean,
                    "sd": scaler.std,
                    "state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                }
                temp = args.out / "model.tmp"
                torch.save(checkpoint, temp)
                temp.replace(args.out / "model.pt")
            score = "" if args.last else f"   validation {row['score']:.5f} MPa"
            print(f"Block {epoch:3d}   loss {mean:.6f}" + score, flush=True)
    saved = torch.load(args.out / "model.pt", weights_only=True, map_location="cpu")
    expected = history[-1] if args.last else min(history, key=lambda r: r["score"])
    if saved["record"] != expected:
        raise RuntimeError("Checkpoint selection disagrees with training history")
    net.load_state_dict(saved["state"])
    print(f"Saved block {expected['epoch']} to {args.out / 'model.pt'}", flush=True)
    return saved


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Directory from single_probe.generate")
    p.add_argument("--out", type=Path, required=True, help="New directory for this fit")
    p.add_argument("--model", choices=FACTORIES, default="linear_geo")
    p.add_argument(
        "--design",
        choices=("oblique", "runs", "random", "cycle", "pairs", "group", "diameter"),
        default="oblique",
    )
    p.add_argument("--target", choices=("cst", "p1", "q1", "q2", "four"), default="cst")
    p.add_argument(
        "--augment",
        choices=("none", "sign", "scale"),
        default="none",
        help="Rescale the observed action and its stress together",
    )
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--batch", type=int, default=50, help="Plates per batch")
    p.add_argument("--budget", type=int, help="Select this many stratified plates")
    p.add_argument("--epochs", type=int, default=160, help="Number of optimization blocks")
    p.add_argument(
        "--steps-per-block", type=int, help="Default is one pass. Use 58 for fixed updates"
    )
    p.add_argument("--last", action="store_true", help="Save the final iterate and skip validation")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument(
        "--cache-device",
        action="store_true",
        help="Keep all training batches on the selected device",
    )
    return p


def main():
    with threadpool_limits(limits=1, user_api="blas"):
        train(parser().parse_args())


if __name__ == "__main__":
    main()
