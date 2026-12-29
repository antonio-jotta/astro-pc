# Code and tests

## Repository layout

Run commands from the repository root, next to [README.md](../README.md).
Python loads [astropc/__main__.py](../astropc/__main__.py) when you run
`python -m astropc`.

| Directory | Contents |
|---|---|
| [astropc/](../astropc/) | Command line, learning rules, run management and analysis |
| [reproduction/experiments/](../reproduction/experiments/) | Training scripts, MNIST queue and validation |
| [reproduction/paper/](../reproduction/paper/) | Statistical comparisons, figure generation and source checksums |
| [tests/](../tests/) | CPU regression tests and an optional CUDA check |
| `results/experiments/` | Training outputs and the report from local runs |
| `results/report/` | Report from Supplementary Data Sheets 1 and 2 |
| `results/validation/` | Local validation receipts and replay checks |

The [reference scripts](../reproduction/experiments/testing/) under
`reproduction/experiments/testing/` implement the experiments. The test suite
itself lives in `tests/`. To reproduce the paper, use the commands in the
[experiment guide](experiments.md#paper-map). They select the parameters
and data splits for each protocol.

## From a command to a result

| Responsibility | Source |
|---|---|
| Paper protocols, seed sets and prerequisites | [Experiment catalogue](EXPERIMENT_INVENTORY.csv), [registry](../astropc/registry.py) |
| Options, plans and dispatch | [CLI](../astropc/cli.py), [plans](../astropc/plans.py), [runners](../astropc/runners.py) |
| Predictive coding and astrocyte controller | [Core model and learning rules](../astropc/core/) |
| XOR inference sweep | [Sweep](../reproduction/experiments/xor_sweep.py) |
| MNIST training and evaluation | [Launchers](../astropc/experiments.py), [queue](../reproduction/experiments/run_experiments.py) |
| MNIST learning rate and component contributions | [Calibration, paired training and analysis](../reproduction/experiments/step_size_control/), [protocol and outputs](experiments.md#mnist-learning-rate-study) |
| MNIST depth scaling | [Pairing and checkpoints](../astropc/mnist_depth.py), [training](../reproduction/experiments/depth_mnist.py), [analysis](../astropc/analysis/mnist_depth.py) |
| Non-finite training metrics | [Divergence records](../astropc/divergence.py) |
| Numerical XOR and step-response plots | [Figures 3–5 and S1](../astropc/analysis/xor.py) |
| Frontiers Supplementary Data Sheet 1 | [Reader and integrity checks](../astropc/analysis/measurements.py) |
| Frontiers Supplementary Data Sheet 2 | [Bundled measurements and provenance](../reproduction/paper/step_size_control/README.md) |
| Paper tables and figures | [Report](../astropc/analysis/paper.py), [local MNIST analysis](../astropc/analysis/local.py), [reference analysis](../reproduction/paper/) |

Use `python -m astropc run NAME --plan --verbose` to inspect the actual
launcher, input files and output paths. The [experiment guide](experiments.md)
lists the protocols used for each result.

## Reproducibility

The [switching adapter](../reproduction/experiments/switch_protocol.py) sets
coupling before either reference stage constructs its model. Both adapters
are covered by the optimized worker validation receipt.

`report paper --input DIR` reads local observations, including the pilot and
paired measurements under `DIR/mnist-step-size/`. A missing experiment leaves
the report partial. `report paper --measurements DIR` or `--measurements FILE.zip`
validates [Sheet 1](../astropc/analysis/measurements.py), the bundled Sheet 2
measurements and the [code manifest](../reproduction/paper/sources.json).
The [analysis](../astropc/analysis/supplement.py) checks 16 tables against
Sheet 1. The learning-rate study supplies two more, Tables 5 and S10.
Full reports use [the revised table numbers](experiments.md#reading-the-paper-report).
Both paths build the [offline index](../astropc/analysis/paper_index.py)
from the staged figures and numerical tables before publication. This includes
the automatic report at the end of `run paper`. The report lists `index.html`
with the other exported files in `reconstruction.json`. The same output checks
protect an existing user-created index. Use a fresh destination for a different source.

Both paths call the same [paired statistics](../reproduction/paper/matched.py),
[within-seed visit calculations](../reproduction/paper/returns.py),
[MNIST curve computation](../reproduction/experiments/testing/mnist/s3/plot.py)
for Figure S2 and [Table S9 analysis](../astropc/analysis/mnist_depth.py).
A local report never fills missing cells from an archive. The depth analysis
validates initialization and sample order before accepting a pair.

The [reference implementation](../reproduction/experiments/testing/training/vendor/)
is pinned to `2db791e`. The [optimized implementation](../reproduction/experiments/optimized_pc.py)
requires a [validation receipt](../reproduction/experiments/README.md#validation)
for the current environment. Changing the model, update rules or sample
order can invalidate comparisons even when tensor shapes match.

Load only trusted checkpoints. Keep the configuration, model and optimizer
state, random number generator state and metrics together. The depth
protocol verifies the initialization and sample order before accepting
a pair.

## Software tests

Run the suite from the repository root in the [CPU environment](../README.md#installation).

```bash
python -B -m unittest discover -s tests
```

The suite starts a separate interpreter for the pinned implementation
and checks that its checkpoints load correctly in the package.
The default tests use synthetic measurements and the bundled learning-rate
data. Set `ASTROPC_SHEET` to the Frontiers Sheet 1 ZIP or the extracted
directory for the optional full-report integration test.
Run `python -B tests/optimized_worker.py --cuda`
to check CUDA Graph capture and replay on a GPU.

Some Windows CPU builds round the multiply and add separately during
PyTorch layer initialization. The depth test checks the native weights
and the published weights from the same random draws, plus all 50 sample
orders for each seed. On these builds, training still rejects a different
initialization. Use Linux or WSL with the reference rounding for `run depth`.
