"""Select training observations and prepare the two endpoint descriptions."""

from collections import defaultdict
from itertools import chain
from pathlib import Path

import numpy as np

from .allocation import assign_four, assign_two, descriptor, subset
from .data import group, identity, iter_meshes
from .geometry import norm
from .graphs import Scaling, label, pack, supervised_view


def plan(cases, count, seed, design, target):
    ids, flips = subset([c["family"] for c in cases], count, seed)
    if design == "oblique":
        if target == "four":
            raise ValueError("Choose a four-mode allocation for matrix4")
        return ids, flips, [None] * len(ids)
    full_pairs = (
        len(cases) == count == 2900
        and design == "pairs"
        and target != "four"
        and seed in (41, 42, 43)
    )
    selected = cases if full_pairs else [cases[i] for i in ids]
    X = np.stack([descriptor(c) for c in selected])
    lengths = np.array([norm(c["vertices"][1] - c["vertices"][2]) for c in selected])
    choose = assign_four if target == "four" else assign_two
    codes = choose(X, lengths, seed, design)
    return ids, flips, codes[ids] if full_pairs else codes


def batches(data, model, design, target, count, seed, size, validate):
    """Read training and optionally validation geometries. Never open an evaluation file."""
    source = Path(data)
    cases = list(iter_meshes(source / "train.npz"))
    ids, flips, codes = plan(cases, len(cases) if count is None else count, seed, design, target)
    seen = {identity(c) for c in cases}
    if len(seen) != len(cases):
        raise ValueError("Duplicate training geometry")
    training, assignments = [], []
    for start in range(0, len(ids), size):
        pair = ([], [])
        for j in range(start, min(start + size, len(ids))):
            c = cases[ids[j]]
            q, y = label(c, codes[j], target)
            assignments.append(
                {"plate": int(ids[j]), "first_view": int(1 - flips[j]), "action": q.tolist()}
            )
            for k in (0, 1):
                pair[k].append(supervised_view(c, bool(k ^ flips[j]), model, q, y))
        training.append(tuple(pack(batch) for batch in pair))
        if len(training) % 10 == 0:
            print(f"Prepared {len(assignments)} of {len(ids)} observations", flush=True)
    scaler = Scaling.fit(chain.from_iterable(training))
    validation = defaultdict(list)
    if validate:
        groups = defaultdict(list)
        for c in iter_meshes(source / "validation.npz"):
            key = identity(c)
            if key in seen:
                raise ValueError("A validation geometry occurs more than once or overlaps training")
            seen.add(key)
            groups[group(c["family"])].append(c)
        for tag, rows in groups.items():
            for i in range(0, len(rows), size):
                validation[tag].append(
                    pack(
                        [
                            supervised_view(c, False, model, *label(c, None, target))
                            for c in rows[i : i + size]
                        ]
                    )
                )
        if set(validation) != {"standard", "super", "clearance"}:
            raise ValueError("Validation needs all three sampling groups")
    return training, validation, scaler, assignments
