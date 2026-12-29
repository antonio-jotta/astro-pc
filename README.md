<h1 align="center">Astro-PC</h1>

<p align="center">
  <strong>Astrocyte-inspired control of plasticity in predictive coding</strong><br>
  António Jotta &nbsp;·&nbsp; Sérgio Pequito<br>
  <em>Instituto Superior Técnico, Universidade de Lisboa</em>
</p>

<p align="center">
  Manuscript submitted to <em>Frontiers in Control Engineering</em>
</p>

<p align="center">
  <a href="#reproduce-the-paper">Reproduce&nbsp;the&nbsp;paper</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#quick-start">XOR&nbsp;example</a> &nbsp;·&nbsp;
  <a href="#experiments">Experiments</a> &nbsp;·&nbsp;
  <a href="docs/experiments.md#paper-map">Tables&nbsp;&amp;&nbsp;figures</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

This repository contains the training code, protocols and analysis for the
manuscript and its supplement. Astro-PC is also the subject of António Jotta’s
[MSc thesis](#citation) in Electrical and Computer Engineering.

## Reproduce the paper

After [installation](#installation), run **one command** from the repository
root. Choose the source of your measurements below. Both options generate an
offline HTML report in manuscript order. Open it in your browser and keep
the report folder together so the image, PDF and CSV links work.

### Use the supplementary data (CPU)

To verify the reported results, save the [Supplementary Data Sheet 1](docs/experiments.md#frontiers-supplementary-data-sheet-1)
ZIP from the Frontiers article in the repository root. The repository already
includes the [measurements from Sheet 2](reproduction/paper/step_size_control/README.md)
for the MNIST learning-rate study. Use Sheet 1 data edition 2.5.2 for
[Figure S1](docs/experiments.md#xor), which uses the same state coupling
(0.5) as the main XOR diagnostic. The index now locates the replay controls in
[Table 6, Section 5.4.2](docs/experiments.md#frontiers-supplementary-data-sheet-1).

```bash
python -m astropc report paper --measurements Supplementary_Data_Sheet_1_Astro-PC.zip
```

**Open `results/report/index.html`.** The command verifies the measurements,
recomputes and checks all 18 numerical tables, and rebuilds the eight figures.
It runs offline without training or downloading MNIST. If you already extracted
the ZIP, pass the path to `Astro-PC-data` after `--measurements` instead.

### Train from scratch (CUDA)

Use Linux or WSL with a CUDA-capable GPU and a fresh output directory.
No supplementary files are required. The first run downloads and verifies
MNIST if it is missing.

```bash
python -m astropc run paper
```

**Open `results/experiments/report/index.html`.** The command runs the full
study in dependency order and builds the report from your measurements.
It includes the [MNIST learning-rate study](#mnist-learning-rate-study)
for Tables 5 and S10.
The 175 full-data MNIST switching runs in Supplementary Data Sheet 1 use
the same [separate training and test noise seeds](docs/experiments.md#switching-and-paired-statistics)
as the training command.

## Installation

From the repository root, set up only the Python 3.10 environment you need.

### CPU

Use this environment on Linux or Windows for the supplementary data or the
[XOR example](#quick-start).

```bash
conda env create -f environment.yml
conda activate astro-pc-cpu
python -m pip check
```

Alternatively, in a fresh Python 3.10 virtual environment run
`python -m pip install -r requirements.txt` and `python -m pip check`.

### CUDA

Check the [GPU setup guide](docs/experiments.md#environments-and-data) first,
especially for Blackwell GPUs. For Linux or WSL with a GPU compatible with
the supplied CUDA 12.4 build, run

```bash
conda env create -f reproduction/experiments/environment.yml
conda activate astro-pc-cu124
python -m pip check
```

**Optional acceleration.** The launcher uses the reference MNIST worker
unless it finds a matching [validation receipt](reproduction/experiments/README.md#validation).
Run `python -m astropc validate` to check the optimized worker after changing
the hardware, environment or source files.

## Quick start

This optional 50-epoch XOR example saves numerical records
and draws Figures 4–5 in `results/experiments/xor/`.

```bash
python -m astropc run xor --seed 0
```

Rebuild all eight panels from the same run without training.

```bash
python -m astropc report xor
```

<p align="center">
  <img src="docs/xor_train_test_accuracy.jpg" width="416" alt="Noisy XOR training and test accuracy rise towards 97%.">
  <img src="docs/effective_gain_trajectories.jpg" width="348" alt="Effective gain above one peaks early in all four layers and gradually approaches zero.">
</p>

<p align="center">
  <em>Figure 4 (a, d) · Noisy XOR, training seed 0 and test seed 1.</em>
</p>

## Experiments

The [experiment guide](docs/experiments.md#paper-map) maps each table and
figure to commands, seeds, dependencies and outputs. Use `python -m astropc list`
for the catalogue.

- Preview the study without training or writing files with
  `python -m astropc run paper --plan`.
- Check progress with `python -m astropc status paper`.
  Only one launcher can train in a given study directory at a time.

### Where results go

The commands create these directories as needed. Git ignores `results/`
and the source ZIP excludes it.

| Directory | Contents |
|---|---|
| `results/report/` | Tables, figures and `index.html` rebuilt from the supplementary data |
| `results/experiments/` | Local runs grouped by experiment, with the study report in `report/` |
| `results/validation/` | Local checks of the optimized MNIST implementation |

For a separate study, use `run paper --output DIR`. Its report goes to
`DIR/report/index.html`. With `report paper --output DIR`, the report goes
directly to `DIR/index.html`.

### Rebuild a report from existing runs

If you already have local measurements in `results/experiments`, regenerate the
report without training. This step is optional because `run paper` builds the
report automatically.

```bash
python -m astropc report paper --input results/experiments
```

The [local report](docs/experiments.md#reports) marks incomplete studies as
partial and lists missing inputs in `reconstruction.json`. To add Tables 5
and S10 to an older study, follow the [learning-rate instructions](docs/experiments.md#mnist-learning-rate-study).
Choose a fresh `--output` directory when changing the source of a report.

### MNIST learning-rate study

To reproduce Tables 5 and S10 alone on CPU, choose one of the following
commands. The first uses the bundled measurements. The second selects a
constant rate for PC on validation images, then trains eight configurations
from scratch with 25 paired seeds.

```bash
python -m astropc report mnist-step-size
python -m astropc run mnist-step-size --workers 8
```

Look for `table5.csv` and `table_s10.csv` in
`results/report/sections/mnist-step-size/` after the first command or
`results/experiments/mnist-step-size/` after the second. The
[experiment guide](docs/experiments.md#mnist-learning-rate-study) covers
the selection rule, the eight configurations and local reports.

### MNIST switching

MNIST switching uses state coupling **0.5** wherever enabled. Seven
configurations at 60,000 images and three at 512 images each use 25 seeds.
The design yields 250 runs and 18,750 evaluations. See the [experiment
guide](docs/experiments.md#switching-and-paired-statistics) for test families
and the five-seed controls.

For the 60,000-image panel alone, use the following command in a fresh
directory. The default runs the three main methods (75 runs). `--variants all`
adds the four ablations for all 175 runs.

```bash
python -m astropc run mnist-switching --seeds 0-24 --variants all --output results/switching
```

The [switching instructions](docs/experiments.md#run-the-switching-panels)
cover the reduced panel, separate queues and the protocol and checksum
required for local CSV exports.

## Explore the code

Run `python -m astropc --help` from the directory containing this README.
The [astropc](astropc/) package provides the commands, learning rules and
analysis. [reproduction](reproduction/) contains the experiment scripts
and the reference implementation used by those commands.

[Learning rules](astropc/core/) · [Experiment launchers](astropc/runners.py) ·
[Analysis](astropc/analysis/) · [Source map](docs/architecture.md) ·
[Regression tests](docs/architecture.md#software-tests)

## Citation

**Paper**<br>
António Jotta and Sérgio Pequito. *Astrocyte-inspired control of plasticity in predictive coding.*

**MSc thesis**<br>
António Jotta. *Astrocyte-inspired decentralized control for credit assignment
in artificial neural systems*. Instituto Superior Técnico, Universidade de Lisboa.
Supervised by Sérgio Pequito.

For the software, use [CITATION.cff](CITATION.cff) and include the release tag
or commit you used.

## License

[MIT](LICENSE). The [reference implementation](reproduction/experiments/testing/training/vendor/LICENSE)
retains its own license. Dataset and dependency licenses are separate.
