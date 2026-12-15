# Mesh and load interface

[Back to the project](../README.md) / [Feature definitions](features.md)

With a standalone mesh, install `.[learn]` and download a [pretrained model](weights.md#get-a-checkpoint). Use the mesh path directly in `single_probe.predict`. The generator is optional for this workflow.

## A standalone mesh

Use an uncompressed or compressed NumPy archive with three arrays. The [mesh reader](../single_probe/mesh.py) accepts both triangle windings and reconstructs the inner loops from the boundary edges.

| Array | Shape | Meaning |
|---|---|---|
| `xy` | `[N,2]` | Global node coordinates in mm |
| `tri` | `[E,3]` | Zero-based integer indices of three-node triangles |
| `vertices` | `[4,2]` | Four outer corners in cyclic order, each matching a mesh node |

The outer quadrilateral must be strictly convex. The edge from vertex 0 to 3 is clamped and the opposite edge from 1 to 2 is loaded. The remaining edges are free. Use one connected conforming mesh, with disjoint closed holes and no duplicated or unused nodes. Reversing the entire corner sequence preserves the physical boundary conditions.

After the [quick start](../README.md#train-and-evaluate-a-plate-model), extract one mesh for a standalone prediction.

```python
import numpy as np
from single_probe.data import iter_meshes

plate = next(iter_meshes("data/demo/benchmark.npz"))
np.savez("runs/mesh.npz", **{key: plate[key] for key in ("xy", "tri", "vertices")})
```

```bash
python -m single_probe.predict --model runs/demo/model.pt --mesh runs/mesh.npz --force -1200 1600 --out runs/standalone.npz
```

Use `--index` for a generated collection. For a standalone mesh the only valid index is zero.

## Units and predictions

The two-input interface takes the **total global force** in newtons. Internally, the inward normal and the tangent from vertex 0 to 3 form the columns of an orthogonal matrix `Q`. For a loaded edge of length `L`, the local line load is `Q.T @ F / L` in N/mm. The nominal finite element solver splits the force equally over loaded nodes. Consistent traction is available in the patch and four-mode experiments.

The network predicts local signed stress for both endpoint orders. The predictor rotates both tensors back to global coordinates and averages them before computing von Mises stress. The stress components are ordered as `xx, yy, xy`, with physical shear stress. Use a checkpoint you trained or obtained from a trusted source.

| Output | Shape | Meaning |
|---|---|---|
| `signed_mpa` | `[N,3]` | Signed global stress under the requested load |
| `von_mises_mpa` | `[N]` | Equivalent stress under that load |
| `operator` | `[N,3,2]` or `[N,3,4]` | Linear models only. Two global columns in MPa/N or four local traction columns in MPa per N/mm, with global stress components |
| `critical_load_N` | `[2]` | Global force vector giving the highest predicted rim stress at the specified magnitude |
| `angle_deg` | scalar | Critical direction in degrees modulo 180 |
| `critical_node` | scalar | Zero-based mesh index of the predicted hotspot |
| `peak_mpa` | scalar | Maximum predicted rim stress over all directions |

The four critical quantities require a nonzero resultant, at least one hole and a two-input linear model. The peak over all angles can exceed the maximum under the originally requested load. The code uses the largest eigenvalue of the two-by-two matrix `A.T @ J @ A` at every rim node, where `J` is the [plane-stress von Mises matrix](../single_probe/mechanics.py).

For a four-mode fit, replace `--force` with `--tractions 3.5 -3.5 3.5 -3.5`. In order, these are uniform normal and tangential tractions, then normal and tangential tractions multiplied by `sqrt(3) (2s-1)`. The coordinate `s` runs from 0 at corner 1 to 1 at corner 2. All four coefficients have units of N/mm. Reversing the corner order negates coefficients 2 and 3 in this one-based list.

## Applicability

The training distribution consists of 1 mm steel plates in small-strain plane stress, with Young's modulus 210,000 MPa and Poisson's ratio 0.30. The geometry reader checks mesh consistency. Acceptance of a new mesh alone does not establish prediction accuracy for its shape, boundary conditions, material or resolution. Sharp corners and changes in contact or yield state require separate analysis.
