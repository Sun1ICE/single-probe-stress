"""List, download and verify pretrained models from the v1.1.0 release."""

import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

BASE_URL = "https://github.com/Sun1ICE/single-probe-stress/releases/download/v1.1.0/"


@dataclass(frozen=True)
class Checkpoint:
    experiment: str
    seed: int
    model: str
    target: str
    asset: str
    sha256: str

    @property
    def filename(self):
        return f"{self.experiment}_{self.seed}.pt"


def catalog():
    """Return the packaged index without making a network request."""
    with files("single_probe").joinpath("checkpoints.csv").open(encoding="ascii") as stream:
        return [
            Checkpoint(
                row["experiment"],
                int(row["seed"]),
                row["model"],
                row["target"],
                row["asset"],
                row["sha256"],
            )
            for row in csv.DictReader(stream)
        ]


def assets():
    return json.loads(files("single_probe").joinpath("assets.json").read_text(encoding="ascii"))


def select(experiment, seeds=None, *, all_seeds=False):
    """Find a single experiment. By default choose the first available seed."""
    choices = {c.seed: c for c in catalog() if c.experiment == experiment}
    if not choices:
        raise ValueError(f"Unknown experiment {experiment!r}. Use --list to see the catalog.")
    if seeds is not None and all_seeds:
        raise ValueError("Choose explicit seeds or all seeds")
    if all_seeds:
        seeds = sorted(choices)
    if seeds is None:
        seeds = [min(choices)]
    if not seeds or set(seeds) - choices.keys():
        raise ValueError(f"Available seeds for {experiment}: {sorted(choices)}")
    return [choices[k] for k in dict.fromkeys(seeds)]


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_asset(name, record, source):
    size = record["bytes"]
    if source is None:
        stream = urllib.request.urlopen(BASE_URL + name, timeout=180)
    else:
        stream = (Path(source) / name).open("rb")
    with stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Release asset failed verification: {name}")
    return data


def _save(data, entry, out):
    if hashlib.sha256(data).hexdigest() != entry.sha256:
        raise ValueError(f"Checkpoint failed verification: {entry.filename}")
    dest = out / entry.filename
    # A hard link makes the complete file visible at once without replacing a local fit.
    with tempfile.TemporaryDirectory(dir=out) as temp:
        path = Path(temp) / entry.filename
        path.write_bytes(data)
        try:
            os.link(path, dest)
        except FileExistsError:
            if _digest(dest) != entry.sha256:
                raise FileExistsError(f"Refusing to replace {dest}") from None
        except OSError:
            # Some removable drives and network shares do not support hard links.
            with dest.open("xb") as handle:
                handle.write(data)
    return dest


def fetch(experiment="linear_geo", seeds=None, *, all_seeds=False, out="weights", source=None):
    """Fetch one experiment. Use a directory of original release assets for offline use."""
    selected = select(experiment, seeds, all_seeds=all_seeds)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pending = defaultdict(list)
    for entry in selected:
        path = out / entry.filename
        if path.exists():
            if _digest(path) != entry.sha256:
                raise FileExistsError(f"Refusing to replace {path}")
        else:
            pending[entry.asset].append(entry)
    records = assets()
    for name, group in pending.items():
        data = _read_asset(name, records[name], source)
        if name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                for entry in group:
                    _save(archive.read(entry.filename), entry, out)
        else:
            if len(group) != 1 or group[0].filename != name:
                raise ValueError("Inconsistent checkpoint catalog")
            _save(data, group[0], out)
    return [out / entry.filename for entry in selected]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list", action="store_true", help="Show experiment names and available seeds")
    p.add_argument("--model", help="Experiment identifier in the catalog (default: linear_geo)")
    which = p.add_mutually_exclusive_group()
    which.add_argument("--seed", type=int, nargs="+", help="One or more seed numbers")
    which.add_argument("--all-seeds", action="store_true", help="Fetch all seeds of one experiment")
    p.add_argument(
        "--source", type=Path, help="Offline directory containing original release assets"
    )
    p.add_argument("--out", type=Path, default=Path("weights"), help="Checkpoint directory")
    args = p.parse_args()
    if args.list:
        groups = defaultdict(list)
        for entry in catalog():
            if args.model is None or entry.experiment == args.model:
                groups[(entry.experiment, entry.model, entry.target)].append(entry.seed)
        if not groups:
            p.error("Unknown experiment. Use --list without --model to see the catalog.")
        print(f"{'Experiment':30s} {'Architecture':20s} {'Target':7s} Seeds")
        for (label, model, target), values in groups.items():
            print(f"{label:30s} {model:20s} {target:7s} {' '.join(map(str, sorted(values)))}")
        return
    try:
        paths = fetch(
            args.model or "linear_geo",
            args.seed,
            all_seeds=args.all_seeds,
            out=args.out,
            source=args.source,
        )
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        p.error(str(exc))
    for path in paths:
        print(f"Verified {path}")


if __name__ == "__main__":
    main()
