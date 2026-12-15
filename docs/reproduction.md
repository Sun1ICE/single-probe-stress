# Reproduction guide

[Back to the project](../README.md) / [Geometry features](features.md) / [Mesh interface](mesh.md)

To reproduce predictions without training, follow the [pretrained model guide](weights.md). The release includes all three nominal linear low-rank fits and all three quadratic patch priors.

All commands start in the repository root. Use a fresh directory for each run. Keep Python assertions enabled for the solver checks. The base installation runs graph diffusion, optimal recovery and finite element calculations on supplied meshes. Install `.[mesh]` to generate meshes, `.[learn]` for training and inference, or `.[all]` for all examples and tests.

## Probe recovery and graph diffusion

```bash
python -m pip install -e .
python -m single_probe.diffusion --dim 1 --budget 64 --csv runs/scalar.csv
python -m single_probe.diffusion --dim 2 --budget 256 --csv runs/two.csv
python -m single_probe.diffusion --dim 4 --budget 256 --csv runs/four.csv
python -m single_probe.diffusion --certificates --csv runs/bounds.csv
python examples/check_paper.py
```

The first three runs compare designs on an 8 by 8 graph with 112 undirected edges. Each trial generates a new operator family. The scalar experiment uses four sources and the multidimensional experiments use two. The kernel is Matern 3/2 with length 0.10 and nugget `1e-6`. The `trend` column fits a constant matrix by generalized least squares using observations alone.

The scalar budgets in the study were 16, 32, 64 and 128. The multidimensional budgets were 64, 256 and 1,024. Use `--length` to vary the kernel length. The `repeat` design splits the same observation budget over fewer locations. The `all` design records every column at every location and costs more. All errors pool squared Frobenius norms over the 512 queries within a family before computing the mean of family percentages.

For a problem of your own, a row of `U` specifies the applied probe and a row of `Y` contains its measured vector response. The weights depend only on geometry, probes and assumed bounds.

```python
import numpy as np
from single_probe.recovery import certificate, cyclic, recover

sites = np.array([0.1, 0.3, 0.6, 0.9])
U = np.eye(2)[cyclic(sites, 2)]
Y = np.array([[1.0, 0.2], [0.6, 1.2], [1.1, 0.3], [0.7, 1.1]])
bounds, W = certificate(U, abs(sites[:, None] - sites), abs(sites - 0.45), L=1.2, eps=0.01)
operator = recover(W[None, :, :], Y)[0]  # output components by input directions
np.testing.assert_allclose(W @ U, np.eye(2))
print(bounds, operator)
```

The column certificate assumes a valid Lipschitz constant `L`, observation noise bounded by `eps`, and a unit one-norm probe budget. A cycle on a line attains the distance to the d-th nearest site in the coverage term, where d is the input dimension. The factor-three guarantee for a general metric concerns worst-case coverage. It does not predict the error of a trained network.

## Generate the study geometry

```bash
python -m pip install -e ".[all]"
python -m single_probe.generate --profile study --out data/study
python examples/check_paper.py --data data/study
```

| Split | Plates | Nodes | Triangles | Purpose |
|---|---:|---:|---:|---|
| train | 2,900 | 925,194 | 1,606,447 | One action per plate |
| validation | 630 | 201,788 | 351,899 | Oblique-load checkpoint selection |
| benchmark | 480 | 155,567 | 269,158 | 12 families of 40 |
| replication | 240 | 76,711 | 132,578 | 12 families of 20 with separate seeds |

[Generation](../single_probe/generate.py) writes coordinates, local connectivity, corner vertices, family names, sizes and a single oblique force to each packed split. The solver calculates labels at run time. The generator checks for duplicate outer plates across the requested splits. The counts above use Gmsh 4.14.0 with one meshing thread. Meshing libraries and floating-point arithmetic can affect node placement across platforms.

The 19 training strata combine six count-by-shape families of circles and squares, ten single-hole clearance strata and three superellipse families. The clearances span 10 to 60 mm in 10 mm intervals. Each global force component is drawn uniformly from 1,000 to 2,000 N.

## Registered deformation paths

Start from the study geometry. To run just this section, use `--splits benchmark` at generation time. For a quick check, substitute the demo benchmark, set `--level 0` and use `--count 1`. The study check expects all 24 paths at level 2.

```bash
python -m single_probe.paths --mesh data/study/benchmark.npz --level 2 --count 24 --workers 3 --out runs/paths
python -m single_probe.calibrate --paths runs/paths --out runs/direct
python examples/check_paper.py --paths runs/paths
```

The first two plates per family give 24 paths. Each path has 16 observation sites and 64 disjoint queries. The map stretches the plate in the clamp-normal direction by a factor of `0.75 + 0.5 t`. At level 2, every parent triangle has 16 descendants. The six-node element calculation integrates traction consistently, averages the three signed components over each parent, then averages incident parents equally at each original vertex.

The full calculation solves 1,920 geometries and 7,680 traction columns. A given design sees one action per observation site. The other columns supply reference fields for evaluation and for comparing designs. Lower the worker count to reduce peak memory.

- `runs/paths/summary.csv` gives the mean coverage ratio, the percentage of queries with ideal coverage, and the root mean square field error. Design probabilities are evaluated exactly, including balanced random and block permutations.
- `runs/direct/summary.csv` compares nearest-column and straight-line recovery for budgets of 2, 4, 8 and 16. Straight lines extrapolate outside the measured range. The noise column assumes independent multiplicative errors of standard deviation 1%.
- `runs/direct/decisions.csv` separates peak loss at the chosen direction, peak magnitude error and hotspot identity. The tolerance audit estimates slopes retrospectively over the 80 states. Those slopes are unavailable when predicting a new state.

To correct a frozen prior, [download the three original patch models](weights.md#correct-a-model-on-registered-paths) or fit a new one using the commands below. The command accepts multiple checkpoint paths after `--prior`. For the three-seed experiment, train separate fits with seeds 41, 42 and 43.

```bash
python -m single_probe.train --data data/study --model linear_geo --target q2 --seed 41 --out runs/patch41
python -m single_probe.calibrate --paths runs/paths --prior runs/patch41/model.pt --out runs/corrected
```

The correction adds recovered residuals to model predictions at each query. Fitting the patch model requires quadratic finite element calculations for the training and validation sets. Direct path recovery needs no checkpoint.

## Recreate the figure

```bash
python examples/plot_recovery.py runs/paths/plate_0002.npz runs/recovery.png
```

The figure uses the first mixed three-hole plate. The tangential and normal probes at `t = 0.46875` and `0.53125` supply the two nearest signed columns for a query at `0.4921875`. The two 7 N/mm components produce a relative signed field error of 0.8482% on this query. The arrows indicate loading directions and the hatched side is clamped.

## Plate training and evaluation

```bash
python -m single_probe.train --data data/study --model linear_geo --seed 41 --out runs/lno41
python -m single_probe.evaluate --model runs/lno41/model.pt --mesh data/study/benchmark.npz --out runs/benchmark41
python -m single_probe.evaluate --model runs/lno41/model.pt --mesh data/study/replication.npz --out runs/replication41
```

CPU is the default. With a CUDA build of PyTorch, add `--device cuda` to training. Use `--cache-device` if all batches fit on the GPU. Repeat with seeds 42 and 43 in new directories. Report the arithmetic mean and sample standard deviation of the three per-fit percentages. The training command never opens a test split.

The full schedule shuffles 58 fixed batches of 50 plates for 160 passes, giving 9,280 AdamW updates. Endpoint order alternates each pass. Training uses a six-block warm-up, cosine decay, weight decay `1e-4` and gradient clipping at unit norm. The [objective](../single_probe/train.py) combines signed and equivalent stress errors on the one assigned action. A reversed description of a plate carries the same physical observation.

For each validation group, add half the rim RMSE to the full-field RMSE in MPa. Combine standard, superellipse and clearance scores with weights 0.4, 0.4 and 0.2. The minimum over block 1 and every fifth block selects the checkpoint. `--last` skips validation and saves the final iterate.

### Model identifiers

| Representation | Linear in the load | Nonlinear in the load |
|---|---|---|
| Low-rank neural operator | `linear_geo` | `geo_lno` |
| Contour graph network | `matrix` | `direct`, `late` |
| Mesh graph network | `linear_mgn` | `mgn` |
| DeepONet | `linear_deep` | `deeponet` |
| Graph U-Net and boundary-oriented graph embedding | | `unet`, `boge` |

For the paired comparison, `odd` enforces signed scaling, `basis` combines the positive axial outputs linearly and `projodd` combines the signed axial outputs. All three use identical initial parameters at a given seed. The first two use two network calls each. `radial`, `odd_radial` and `lno_radial` supply scaling controls. For sign or magnitude augmentation of an observed ray, choose `--augment sign` or `--augment scale`. Feature masks are listed in the [channel guide](features.md#scaling-and-masks).

The two ridge baselines use the same node features, endpoint views and validation criterion. The Fourier variant adds 256 sine and cosine pairs. Both choose a penalty from powers of ten between 1e-12 and 1e-1.

```bash
python -m single_probe.ridge --data data/study --model affine --out runs/affine
python -m single_probe.ridge --data data/study --model fourier --seed 41 --out runs/fourier41
```

### Controlled allocation

```bash
python -m single_probe.train --data data/study --design pairs --budget 100 --steps-per-block 58 --seed 41 --out runs/pairs100
python -m single_probe.train --data data/study --model matrix4 --target four --design diameter --budget 100 --steps-per-block 58 --last --seed 41 --out runs/four100
python -m single_probe.evaluate --model runs/four100/model.pt --mesh data/study/replication.npz
```

Use `runs`, `random`, `cycle` or `pairs` for two-axis designs at 100, 200, 400, 800 or 2,900 plates. The four-mode study uses `runs`, `random`, `cycle`, `group` or `diameter` at 100 or 400 plates. Both studies use seeds 41-48. A stratified subset and its normalization depend only on training geometries. The fixed-update protocol uses 58 updates per block even at the smaller budgets. Omit `--steps-per-block` to make one pass per block.

Each axial probe has magnitude 14 N/mm. `pairs` repeatedly takes the closest available pair in nine standardized geometry coordinates. `group` takes the smallest remaining ball centered on an observed site that contains four sites. `diameter` finds a smallest-diameter quadruple by adding graph edges in increasing distance order. The four-mode evaluation tests eight signed mixtures.

### Reference fields and scoring

The default training target `cst` uses equal nodal forces and incident-element stress averaging. The `p1` target uses consistent loading on linear elements. The `q1` and `q2` targets use quadratic patch averages on meshes with edge lengths h/2 and h/4. Evaluation defaults to the fitted target and can be changed with `--target`.

The two-input test applies a 2 kN resultant at 12 global angles from 0 to 165 degrees. Relative error is 100 times the square root of the sum of squared differences divided by the sum of squared reference values. Pool over plates, nodes and angles first. Full and rim scores use von Mises stress. The signed score pools all three tensor components. For a linear prediction, direction loss evaluates the predicted optimum on the reference operator and compares it with the true optimum.

For a separately available solver reference, use `--reference columns.npz` instead of `--target`. The file must contain `n` (node counts) and `operator` of shape `[sum(n),3,2]` in MPa/N for global X and Y resultants. Optional `test_index` maps each stored plate to its zero-based mesh index. Optional `vertices` and `family` arrays provide alignment checks. Within each plate, node order must match the mesh exactly. The original SHELL181 data are not distributed here.

## Verification

The following values separate original study results from a fresh run of the public code. Percentages are full-field von Mises errors for `linear_geo`.

| Run | Benchmark, SHELL181 | Benchmark, CST | Independent, CST |
|---|---:|---:|---:|
| [Released checkpoints](weights.md#reproduce-the-three-seed-comparison), mean of seeds 41-43 | 2.368% | 2.368% | 2.287% |
| Fresh 9,280-update fit, seed 41 | 2.376% | 2.376% | 2.303% |

The first row was checked by loading the original fits separately. The second row used the generated study meshes and the training command above with CUDA and device caching. The default open evaluation reproduces the CST workflow. The two benchmark references give slightly different values before rounding. Checkpoints and numerical paths can vary with hardware and library versions.

The numerical checks compare reported precision on the diffusion tasks and on regenerated paths. The direct checks run without weights. The 24-path correction results use the three released `q2_linear_geo` fits as priors.

The study-scale check used Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, Gmsh 4.14.0 and PyTorch 2.11.0. The short workflow and tests were also run with Python 3.11 on CPU.
