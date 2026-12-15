# Pretrained models

[Project](../README.md) | [Release files](https://github.com/Sun1ICE/single-probe-stress/releases/tag/v1.1.0) | [Checkpoint index](../single_probe/checkpoints.csv) | [Using your own mesh](mesh.md)

The release contains **906 neural checkpoints and four ridge fits** from 158 experiments. Every file includes the fitted parameters, the 108 training means and standard deviations, the model identifier, stress target, seed and selection rule. The files contain no training meshes or stress labels. The [MIT license](../LICENSE) covers the code and released weights.

## Choose a model

| Use | Experiment for `--model` | Seeds | Load input |
|---|---|---|---|
| Linear low-rank operator on the nominal mesh | `linear_geo` | 41-43 | Global force in N |
| Linear contour GNN | `matrix` | 41-43 | Global force in N |
| Nonlinear low-rank operator | `geo_lno` | 41-43 | Global force in N |
| Nonlinear contour GNN | `direct` | 41-43 | Global force in N |
| Fixed-patch prior for deformation paths | `q2_linear_geo` | 41-43 | Global force in N |
| Matched signed homogeneity and superposition | `odd`, `basis`, `projodd` | 41-48 | Global force in N |
| Four traction modes, diameter groups at 400 sites | `n400_four_diameter` | 41-48 | Four local coefficients in N/mm |

Use **linear_geo** for the nominal two-input result in Table 3. Each seed is a separate fit. The published mean averages three error percentages after scoring each fit separately. Averaging the predicted tensors first gives a different estimator.

## Get a checkpoint

Run these commands in the source directory with Python 3.11 or later. The first listing reads the installed index offline. The downloader retrieves one seed by default. Choose `--all-seeds` or a list such as `--seed 41 43` to retrieve more.

```bash
python -m pip install -e ".[mesh,learn]"
python -m single_probe.weights --list
python -m single_probe.weights --model linear_geo --all-seeds
```

The three main checkpoints are individual downloads of about 0.82 MiB each. All other experiments are grouped in ZIP files by study. Each command downloads the required files, verifies the asset and model SHA-256 hashes, and saves only the requested checkpoints. Matching local files are reused. An existing file with a different hash is left untouched.

- [linear_geo_41.pt](https://github.com/Sun1ICE/single-probe-stress/releases/download/v1.1.0/linear_geo_41.pt)
- [linear_geo_42.pt](https://github.com/Sun1ICE/single-probe-stress/releases/download/v1.1.0/linear_geo_42.pt)
- [linear_geo_43.pt](https://github.com/Sun1ICE/single-probe-stress/releases/download/v1.1.0/linear_geo_43.pt)

For offline use, download the desired assets from the [release](https://github.com/Sun1ICE/single-probe-stress/releases/tag/v1.1.0) into one directory. Keep their original filenames. The following command reads `weights-patches.zip` from `downloads` without a network connection.

```bash
python -m single_probe.weights --source downloads --model q2_linear_geo --all-seeds --out weights
```

Each ZIP also contains a local index and a copy of the license. The full [CSV catalog](../single_probe/checkpoints.csv) lists the experiment, seed, architecture, target, number of training plates, probes per plate, selection rule, selected block, updates through that block, release asset and per-checkpoint digest. The [asset manifest](../single_probe/assets.json) gives sizes and digests for the original downloads.

## Make a prediction

This small example uses a mesh generated from the demo profile. Choose a fresh data directory and output file.

```bash
python -m single_probe.generate --splits benchmark --out data/quick
python -m single_probe.predict --model weights/linear_geo_41.pt --mesh data/quick/benchmark.npz --index 0 --force -1200 1600 --out runs/quick.npz
```

On the verified 319-node example, the maximum hole-boundary stress over all directions at 2 kN is 55.349 MPa at 105.918 degrees modulo 180. This is the optimum on the hole boundary. The output array `von_mises_mpa` gives the stress at every node for the requested force. See [mesh conventions and output units](mesh.md) for details.

The four-mode interface uses uniform normal and tangential tractions followed by linearly varying normal and tangential tractions.

```bash
python -m single_probe.weights --model n400_four_diameter --seed 41
python -m single_probe.predict --model weights/n400_four_diameter_41.pt --mesh data/quick/benchmark.npz --tractions 3.5 -3.5 3.5 -3.5 --out runs/four.npz
```

## Reproduce the three-seed comparison

Generate only the two held-out splits. This command does not generate any training labels.

```bash
python -m single_probe.generate --profile study --splits benchmark replication --out data/heldout
python -m single_probe.evaluate --model weights/linear_geo_41.pt --mesh data/heldout/benchmark.npz
```

For all three fits, use the following Python example after downloading the three main files. The script reports the arithmetic mean and the sample standard deviation of full-field von Mises errors.

```python
from pathlib import Path

import numpy as np
import torch

from single_probe.data import iter_meshes
from single_probe.evaluate import evaluate
from single_probe.predict import Predictor

torch.set_num_threads(2)
for split in ("benchmark", "replication"):
    cases = list(iter_meshes(Path("data/heldout") / f"{split}.npz"))
    values = []
    for seed in (41, 42, 43):
        model = Predictor(f"weights/linear_geo_{seed}.pt")
        _, scores = evaluate(model, cases)
        values.append(scores["full_pct"])
    print(split, values, np.mean(values), np.std(values, ddof=1))
```

| Split and reference | Seed 41 | Seed 42 | Seed 43 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| Benchmark, 480 plates, CST | 2.37714% | 2.39718% | 2.33106% | 2.36846% | 0.03390% |
| Benchmark, 480 plates, SHELL181 | 2.37669% | 2.39671% | 2.33047% | 2.36795% | 0.03397% |
| Independent, 240 plates, CST | 2.30099% | 2.30437% | 2.25669% | 2.28735% | 0.02660% |

The open example computes constant-strain triangle (CST) references. The SHELL181 row was checked separately with the original reference fields. Those solver files are excluded from the release. The [external reference interface](reproduction.md#reference-fields-and-scoring) accepts separately supplied fields.

### Numerical variation

On the same benchmark, the three BOGE fits gave a mean full-field error of 19.25114% on CPU, compared with 19.25115% in the study records. The largest difference in a single plate's full-field error was 0.02286 percentage points across 1,440 plate and seed combinations. Scores may differ slightly across evaluation environments even when the stored parameters match.

## Correct a model on registered paths

Generate the [24 paths](reproduction.md#registered-deformation-paths) at level 2, then load the three priors fitted to quadratic patch averages.

```bash
python -m single_probe.weights --model q2_linear_geo --all-seeds
python -m single_probe.calibrate --paths runs/paths --prior weights/q2_linear_geo_41.pt weights/q2_linear_geo_42.pt weights/q2_linear_geo_43.pt --out runs/priors
```

With two observations, the mean signed error is 15.95469% for direct nearest-column recovery and 2.92087% for nearest-column recovery of the residual. With 16 exact observations, direct linear interpolation gives 0.03941% and linear interpolation of the residual gives 0.04229%.

## Release inventory

| Asset or group | Files | Contents |
|---|---:|---|
| `linear_geo_41.pt` through `linear_geo_43.pt` | 3 | Nominal linear low-rank operator |
| `weights-comparison.zip` | 34 | Other Table 3 models including affine and Fourier ridge |
| `weights-geometry.zip` | 36 | Contour features, endpoint order and first-61-channel controls |
| `weights-load-laws.zip` | 24 | Augmentation and homogeneity controls |
| `weights-paired.zip` | 24 | Matched load laws, eight seeds per rule |
| `weights-patches.zip` | 27 | P1, Q1 and Q2 targets, including the 94-channel control |
| `weights-designs.zip` | 78 | Probe allocations for the contour and low-rank models |
| `weights-budget-{N}.zip` | 308 | Validation-selected fits for 100, 200, 400, 800 and 2,900 plates |
| `weights-passes-{N}.zip` | 256 | Final iterates after 160 passes for 100, 200, 400 and 800 plates |
| `weights-axial-controls.zip` | 40 | Fixed-update controls and signed-homogeneous cyclic experiments |
| `weights-four-mode.zip` | 80 | Five assignments, two budgets and eight seeds |

The 906 neural files comprise 546 validation-selected fits and 360 final iterates. The four ridge fits use a validation-selected penalty. The deterministic affine fit uses seed label 0. The 2,900-plate linear budget study reuses 12 earlier models. For seeds 41-43, use `lr_length_split`, `lr_random_axis`, `lr_cyclic_axis` and `lr_greedy` for the split, random, cycle and pairs assignments. The `n2900_lin_*` entries contain seeds 44-48.

The release preserves all parameter and buffer values and both normalization vectors. The checkpoint configuration uses the public model names. Training paths, machine details and training records are omitted. Each file was reloaded on CPU with strict state matching and tested on held-out meshes. Only load files from a trusted source. Use the supplied downloader to verify the bytes before loading them.
