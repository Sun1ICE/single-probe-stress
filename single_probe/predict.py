"""Predict signed stress on a triangular plate without a finite element solve."""

import argparse
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from .data import iter_meshes
from .geometry import frame, norm, rotate_tensor
from .graphs import Scaling, on_device, pack, view
from .mechanics import critical, von_mises
from .mesh import from_mesh
from .models import LINEAR, make


class Predictor:
    """Average the two endpoint descriptions in global tensor coordinates."""

    def __init__(self, checkpoint, device="cpu"):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.config = state["config"]
        self.name = self.config["model"]
        self.ridge = self.name in ("affine", "fourier")
        self.linear = self.ridge or self.name in LINEAR
        self.modes = 4 if self.name == "matrix4" else 2
        dtype = torch.float64 if self.ridge else torch.float32
        if self.ridge:
            from .ridge import Ridge

            self.net = Ridge(self.name)
        else:
            self.net = make(self.name)
        self.net.load_state_dict(state["state"], strict=True)
        self.device = device
        self.net.to(device).eval()
        self.scaler = Scaling(
            torch.as_tensor(state["mu"], dtype=dtype), torch.as_tensor(state["sd"], dtype=dtype)
        )
        if (
            any(
                t.shape != (108,) or not t.isfinite().all()
                for t in (self.scaler.mean, self.scaler.std)
            )
            or (self.scaler.std <= 0).any()
        ):
            raise ValueError("Invalid checkpoint normalization")

    @torch.inference_mode()
    def predict(self, cases, loads):
        """Return [total nodes, queries, 3] signed stresses in MPa.

        loads[queries,2] are global resultants in N. For matrix4 use four
        local traction coefficients in N/mm instead. An optional leading
        plate axis supplies a separate list of queries for each mesh.
        """
        loads = np.asarray(loads, dtype=float)
        if loads.ndim == 2:
            loads = np.broadcast_to(loads, (len(cases), *loads.shape))
        if (
            not cases
            or loads.ndim != 3
            or loads.shape[0] != len(cases)
            or loads.shape[2] != self.modes
            or not loads.shape[1]
            or not np.isfinite(loads).all()
        ):
            raise ValueError(f"Expected a nonempty list of plates and loads [queries,{self.modes}]")
        graphs, frames, local = [], [], []
        for flip in (False, True):
            for i, c in enumerate(cases):
                Q = frame(c["vertices"][::-1] if flip else c["vertices"])
                ell = norm(c["vertices"][1] - c["vertices"][2])
                frames.append(rotate_tensor(np.eye(3), Q.T))
                graphs.append(view(c, flip, self.name))
                if self.modes == 4:
                    local.append(loads[i] * ([1, -1, -1, 1] if flip else [1, 1, 1, 1]))
                else:
                    local.append((loads[i] @ Q) / ell)
        b = on_device(pack(graphs), self.device)
        if self.ridge:
            b["x"] = b["x"].double()
        b = self.scaler.apply(b)
        forces = torch.as_tensor(np.stack(local, axis=1), dtype=torch.float32, device=self.device)
        values = [self.net(dict(b, force=f.index_select(0, b["gid"]))) for f in forces]
        raw = torch.stack(values, dim=1).cpu().numpy()
        if not np.isfinite(raw).all():
            raise FloatingPointError("The model returned nonfinite stress values")
        global_stress = raw @ np.array(frames)[b["gid"].cpu().numpy()]
        canonical, reversed_view = np.split(global_stress, 2)
        return (canonical + reversed_view) * 0.5

    def operator(self, cases):
        """Recover the model columns per N (two inputs) or per N/mm (four)."""
        if not self.linear:
            raise ValueError("A nonlinear model must be evaluated at each requested load")
        scale = 2000.0 if self.modes == 2 else 14.0
        return self.predict(cases, np.eye(self.modes) * scale).transpose(0, 2, 1) / scale


def load_plate(path, index=0):
    """Read a generated archive or a standalone xy/tri/vertices file."""
    if index < 0:
        raise ValueError("Choose a nonnegative plate index")
    with np.load(path, allow_pickle=False) as z:
        if z["vertices"].ndim == 2:
            if index:
                raise ValueError("A standalone mesh has only index 0")
            return from_mesh(z["xy"], z["tri"], z["vertices"])
    case = next(islice(iter_meshes(path), index, index + 1), None)
    if case is None:
        raise IndexError("Plate index outside the archive")
    return case


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path, help="Trained model.pt")
    p.add_argument("--mesh", required=True, type=Path)
    p.add_argument("--index", type=int, default=0)
    loads = p.add_mutually_exclusive_group(required=True)
    loads.add_argument(
        "--force", nargs=2, type=float, metavar=("FX", "FY"), help="Global resultant in N"
    )
    loads.add_argument("--tractions", nargs=4, type=float, help="Four local coefficients in N/mm")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    model = Predictor(args.model)
    c = load_plate(args.mesh, args.index)
    force = np.array(args.force if args.force is not None else args.tractions)
    if len(force) != model.modes:
        p.error("Use --tractions for matrix4 and --force for two-input models")
    stress = model.predict([c], force[None, :])[:, 0]
    result = {
        "xy": c["xy"],
        "tri": c["tri"],
        "vertices": c["vertices"],
        "hole": c["hole"],
        "load": force,
        "signed_mpa": stress,
        "von_mises_mpa": von_mises(stress),
    }
    if model.linear:
        operator = model.operator([c])
        result["operator"] = operator
        if model.modes == 2 and c["hole"].any() and norm(force) > 0:
            peak = critical(operator, c["hole"], norm(force))
            result.update(
                critical_load_N=peak.direction * norm(force),
                peak_mpa=peak.stress,
                critical_node=peak.node,
                angle_deg=peak.angle,
            )
            print(f"Critical direction at this magnitude   {peak.angle:.3f} deg modulo 180")
            print(f"Rim peak over all directions          {peak.stress:.4f} MPa")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez_compressed(f, **result)
    print(f"Saved {len(stress)} nodal predictions to {args.out}")


if __name__ == "__main__":
    main()
