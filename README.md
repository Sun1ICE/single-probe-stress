# Single-probe stress recovery

[![Tests](https://github.com/Sun1ICE/single-probe-stress/actions/workflows/tests.yml/badge.svg)](https://github.com/Sun1ICE/single-probe-stress/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-MIT-256D67)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-28577C)](pyproject.toml)

**Which load direction produces the largest stress along a hole boundary?** One measured stress field on a plate leaves its response to a perpendicular load unknown. This project recovers the missing response from other geometries, then uses the signed stress tensor to search over all in-plane directions.

![Tangential and normal measurements on neighboring plates, with the recovered oblique response between them](docs/images/recovery.png)

*Two neighboring states supply one load each. At the middle state, the recovered signed field differs from the quadratic finite element reference by 0.85% for this load. The maps show von Mises stress after combining the signed components. [Recreate this example](docs/reproduction.md#recreate-the-figure).*

This is the reference implementation for **Single-probe recovery of linear operators for stress analysis of perforated plates** by Yibing Sun, Kefan Xu, Guanghui Zhang and Yunfan Jiang.

[Download pretrained weights](docs/weights.md) | [Reproduce the experiments](docs/reproduction.md) | [Use your own mesh](docs/mesh.md)

- **Probe allocation.** Cycle through coordinate directions on a line, pair nearby geometries, or group plates by minimum diameter. Compute recovery weights and worst-case error bounds for mixed probes.
- **Registered meshes.** Follow material vertices along a deformation path. Compare nearest-column recovery, linear interpolation and correction of a fixed prior.
- **Unrelated meshes.** Train a low-rank operator or graph network with one signed stress field per geometry. Evaluate full-field and hole-boundary errors, peak magnitude, load-direction loss and hotspot location separately.

## Start with a CPU experiment

Use Python 3.11 or newer in a virtual environment. The diffusion experiment needs neither mesh files nor trained models.

```bash
git clone https://github.com/Sun1ICE/single-probe-stress.git
cd single-probe-stress
python -m pip install -e .
python -m single_probe.diffusion
```

The default run uses 64 observations and 512 separate queries per graph family. The table gives mean relative field errors over 20 families for three estimators in Supplementary Table S2. A dash means that the probe mixes sources, so a nearest observation of a single column is unavailable.

| Source allocation | Nearest column | Kernel | Kernel with fitted trend |
|---|---:|---:|---:|
| Contiguous runs | 20.83% | 73.49% | 16.81% |
| Balanced random | 8.61% | 15.20% | 4.93% |
| Block permutation | 5.27% | 3.42% | 1.29% |
| Cyclic | 4.46% | 3.42% | 1.06% |
| Hadamard mixture | - | 3.42% | 1.06% |
| Skewed mixture | - | 29.06% | 7.51% |
| All four sources at 16 sites | 4.34% | 2.29% | 0.79% |

Run `python examples/check_paper.py` to verify the scalar experiment, the two multidimensional cases in Table 1 and the mixed-probe linear programs.

## Predict with a pretrained model

The [v1.1.0 release](https://github.com/Sun1ICE/single-probe-stress/releases/tag/v1.1.0) provides the fitted models from the study. Start with the linear low-rank operator. Each file includes its own normalization statistics.

**Direct downloads** &nbsp; [Seed 41](https://github.com/Sun1ICE/single-probe-stress/releases/download/v1.1.0/linear_geo_41.pt) | [Seed 42](https://github.com/Sun1ICE/single-probe-stress/releases/download/v1.1.0/linear_geo_42.pt) | [Seed 43](https://github.com/Sun1ICE/single-probe-stress/releases/download/v1.1.0/linear_geo_43.pt)

From the repository root, run the following commands to download one checkpoint, verify its SHA-256 digest, generate a small test set and predict the response to a 2 kN force. On headless Debian or Ubuntu systems, install `libglu1-mesa` if Gmsh cannot load `libGLU.so.1`.

```bash
python -m pip install -e ".[mesh,learn]"
python -m single_probe.weights --model linear_geo --seed 41
python -m single_probe.generate --splits benchmark --out data/example
python -m single_probe.predict --model weights/linear_geo_41.pt --mesh data/example/benchmark.npz --index 0 --force -1200 1600 --out runs/pretrained.npz
```

The [weights guide](docs/weights.md) covers the 906 neural checkpoints, four ridge fits and the three-seed evaluation. The [mesh interface](docs/mesh.md) describes how to supply a plate of your own.

## Train and evaluate a plate model

The short example builds 40 training plates, 19 validation plates and two evaluation sets of 12 plates each. It runs on a CPU.

```bash
python -m pip install -e ".[all]"
python -m single_probe.generate --out data/demo
python -m single_probe.train --data data/demo --model linear_geo --batch 8 --epochs 10 --out runs/demo
python -m single_probe.evaluate --model runs/demo/model.pt --mesh data/demo/benchmark.npz
python -m single_probe.predict --model runs/demo/model.pt --mesh data/demo/benchmark.npz --index 0 --force -1200 1600 --out runs/response.npz
python -m pytest -q
```

The prediction file contains signed stresses in MPa, von Mises stress, the operator columns and the critical direction at the specified force magnitude. The short fit checks the workflow. Use the [study protocol](docs/reproduction.md#plate-training-and-evaluation) for a performance comparison. Give each new experiment a fresh output directory.

## Results in the manuscript

| Experiment | Comparison | Reported result |
|---|---|---|
| Two probes on each of 24 deformation paths | Direct nearest columns vs. nearest residuals | 15.95% vs. 2.92% signed error |
| Sixteen probes on the same paths | Direct linear interpolation, exact observations | 0.039% signed error |
| Four traction modes at 16 sites | Balanced random vs. cyclic assignment | 5.79% vs. 3.26% RMS error |
| Low-rank operator, 480 benchmark plates | Nonlinear vs. linear load law | 6.87% vs. 2.37% full-field von Mises error |
| Linear low-rank operator, 240 independent plates | One oblique load per training plate | 2.29% full-field von Mises error |

The two low-rank architectures differ in how they introduce the load. In a separate matched comparison, training with superposition improved the mean error by **0.12 percentage points** over signed homogeneity. On unrelated plates, minimum-diameter grouping improved local directional coverage without a clear improvement in learned field accuracy.

## Scope and files

The examples use small-strain plane stress, isotropic steel, a 1 mm plate, one clamped edge and the opposite loaded edge. The reference solver uses triangular elements. Nodal stresses at a sharp corner can change under refinement. The fixed-patch experiment averages signed stresses on the original support.

The repository provides source code and deterministic generators. Pretrained models are distributed separately as release assets. Manuscript files, archived training arrays and proprietary solver output are excluded. The paper used SHELL181 for the 480-plate benchmark. The open workflow computes a constant-strain triangle reference on those same meshes and accepts separately supplied reference columns. [Verification notes](docs/reproduction.md#verification) distinguish the two evaluations.

| Guide | Contents |
|---|---|
| [Pretrained models](docs/weights.md) | Download by experiment and seed, verify checksums and replay predictions |
| [Reproduction](docs/reproduction.md) | Study commands, sampling, training, evaluation and numerical checks |
| [Geometry features](docs/features.md) | All 108 node channels and 16 directed-edge channels |
| [Using your own mesh](docs/mesh.md) | Array shapes, load conventions and inference |
| [Recovery methods](single_probe/recovery.py) | Probe assignment, minimax weights, interpolation and residual correction |
| [Models](single_probe/models) | Low-rank operator, contour GNN, mesh graph, DeepONet, Graph U-Net, BOGE and controls |

## Citation and license

Please cite the [associated manuscript](CITATION.cff) if you use this implementation in research.

Released under the [MIT License](LICENSE).
