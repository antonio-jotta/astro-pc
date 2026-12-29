# Reproducing the experiments

Run the commands from the repository root. Prefix entries in the tables with
`python -m astropc`. `list NAME` shows defaults, `run NAME --plan --verbose`
checks the design and `status NAME` reports progress without training.
`run paper` executes the full design on Linux or WSL with CUDA.
It shares `results/experiments/` with the individual commands. For example,
`run xor` writes to `xor/`, `run mnist-static` writes to `static50/seed-N/`
and `run depth` writes to `depth/` inside that directory.
Use `run paper --output DIR` to give a separate study its own base directory.

Start the full study once in a fresh directory. The launcher holds an
exclusive lock on the study directory through the final report. Standalone
MNIST stages and XOR runs also reserve their output directories. The OS
releases each lock when the process exits, even if `run.lock` remains.
Use `status paper` to inspect progress during a run.
Use `report paper --input results/experiments`
to rebuild figures and tables from existing measurements without training.

## Paper map

| Result | Command | Seeds | Design and input |
|---|---|---|---|
| Figures 1–2 | `report paper` | — | Tripartite synapse and Astro-PC diagrams from the paper by Jotta and Pequito |
| Figure 3 | `report paper` | — | Normalized finite memory applied to a unit step, no training |
| Figures 4–5 | `run xor --seed 0` | Train 0, test 1 | Noisy XOR, three 16-unit hidden layers, 50 epochs, active coupling 0.5 |
| Figure S1 | `run xor-smoothing` | Train 0, test 1 | Three smoothing rates with active coupling 0.5 and pruning disabled |
| Pilot selection | `run xor-calibration` | 10000–10002 | PC only, 80 epochs, 1 or 50 inference steps, unscaled and scaled initialization |
| Table 3, Tables S3–S5 | `run xor-sweep` | 0–24 | 6 inference budgets × 7 variants × 25 evaluation seeds, 1,050 distinct fits |
| Table S6 | `run xor-distractors` | 0–11 | Eight inputs, 24 epochs, 1 and 50 steps, 7 variants, 168 fits |
| Table 4 | `run mnist-clean` | 0–24 | `clean2000` and `clean60000`, respectively 96 and 938 updates |
| Table 4 | `run frozen50` | 0–24 | Hold the weights and masks from `mnist-static` fixed and evaluate the full training and test sets |
| Table 5, Table S10 | [`run mnist-step-size`](#mnist-learning-rate-study) | Pilots 1000–1007, evaluation 0–24 | PC calibration and eight paired configurations on 2,000 training images |
| Table 6 | `run mnist-replay` | Recipients 0–4, donors 1000–1004 | Live and replayed schedules at both early learning budgets |
| Table 7, Figure S2 | `run mnist-static` | 0–24 | 50 epochs, 60,000 images, clean and four corrupted tests, PC and Astro-PC |
| Table 8, Table S1 | `run mnist-fgsm` | 0–24 | Attack each static model at radii 0, 0.01, 0.02, 0.03, 0.04 and 0.05 |
| Tables 9–12 | `run mnist-switching --variants all` | 0–24 | 60,000 train and 10,000 test images, three main methods and four ablations |
| Table 10 | `run mnist-switching-small` | 0–24 | 512 train and 1,000 test images, PC, Astro-PC and passive on the same schedule |
| Figure 6, Table S2 | `report returns` | 0–24 | Paired changes between visits, using both switching budgets |
| Tables 4 and 7–11 | `report matched25` | 0–24 | Paired MNIST estimates, intervals and Holm adjustments |
| Table 12 | `run mnist-ablations` | 0–24 | Four intermediate variants × static, FGSM and full switching, 300 tasks plus the comparators above |
| Passive static and FGSM controls | `run mnist-passive` | 0–4 | Independent five-seed panel with weights evaluated after 50 epochs |
| One-epoch diagnostics | `run confidence`, `run pruning-control`, `run curvature` | 0–4 | Use the corresponding `clean60000` checkpoints |
| Figure S2 | `report mnist-curves` | 0–24 | Four train/test curves with mean and sample SD over the same 25 pairs |
| Table S9 | `run depth`, `report depth` | 0–24 | 2, 4, 6 and 8 hidden layers, two methods, 200 outcomes |

The model descriptions, parameter key and conceptual comparison in Table S8
are part of the text. Table S8 includes deep feedback control. It does not
supply any trajectory to Figure S2.

## Environments and data

Follow the [CPU installation](../README.md#installation) for the diagnostic,
statistics and regression tests. Python 3.10, PyTorch 2.6.0+cpu and
torchvision 0.21.0+cpu are the CPU reference versions. The first MNIST
training command downloads and verifies MNIST under `data/MNIST/raw/`.
Reports require neither a dataset download nor a GPU.

For compatible GPUs the separate CUDA 12.4 environment uses Python 3.10,
PyTorch 2.6.0+cu124 and torchvision 0.21.0+cu124.

```bash
conda env create -f reproduction/experiments/environment.yml
conda activate astro-pc-cu124
python -m pip check
python -c "import torch, torchvision; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
python -m astropc validate
```

For Blackwell GPUs use [a CUDA 12.8 build with Blackwell support](https://pytorch.org/blog/pytorch-2-7/).
For example, in a copy of the CUDA environment file select `torch==2.7.1+cu128`,
`torchvision==0.22.1+cu128` and the `cu128` index together. Check the
[official PyTorch build pairs](https://pytorch.org/get-started/previous-versions/)
and the installed driver. Rerun validation for the exact hardware, builds
and source files. A compatible build alone does not establish equivalence.
The launcher uses the optimized engine only with a matching validation receipt.
`--original` selects the 2db791e implementation with the same protocol and
active coupling as the optimized engine.

## Reports

The defaults keep reports from local runs and the supplementary data separate.
Use `--output DIR` to choose a different report directory.
The report records its origin, inputs, available results and any missing
pairs in `reconstruction.json`. A single completed run can provide endpoints.
Intervals require at least two pairs. Subsets are marked partial. Figure S2
requires all 25 static pairs. Figure 6 requires both complete switching budgets.

```bash
python -m astropc report paper --input results/experiments
python -m astropc report matched25 --input results/experiments
python -m astropc report returns --input results/experiments
python -m astropc report mnist-curves --input results/experiments
```

`--input` reads local numerical records, including accepted MNIST queue tasks.
It never imports a missing pair from another study or uses an existing summary
table as evidence. If `DIR/mnist-step-size/` is absent, the paper report marks
the study as partial and lists Tables 5 and S10 as missing. It never substitutes
the bundled measurements. `report paper --input DIR` writes to
`DIR/report/`, as does `run paper --output DIR`. A section such as
`report returns --input DIR` writes to `DIR/report/returns/`.
For an individual XOR run, pass its output directory directly to `report xor --input`.

### Reading the paper report

Open `results/experiments/report/index.html` directly in your browser after
the full run or the first command above. The index needs no server
or internet access. Copy the whole directory to move it.

The contents follow the article and then the supplementary material.
Only numerical tables have CSV exports, so the numbering skips the descriptive
Tables 1, 2, S7 and S8. Select a figure to enlarge it. Figure 6 uses a PNG
preview of the 24 paired estimates and intervals in `figure_06.csv`.
The original layout is available in `context_windows.pdf`. The page shows
selected table columns with up to six significant digits. The CSV links
provide every column at the precision of the calculation.

**Table numbering.** The paper report follows the revised manuscript. The
learning-rate study adds Tables 5 and S10. Tables 5–11 in Supplementary Data
Sheet 1 now appear as Tables 6–12, in the same order. Tables 1–4 and S1–S9
keep their numbers. Standalone commands for the original sections retain the
Sheet 1 filenames for compatibility. For example, `report matched25` exports
`table10.csv` for the same analysis that appears as `table11.csv` in the
paper report.

### Frontiers Supplementary Data Sheet 1

Use the local path of the ZIP or the extracted `Astro-PC-data` directory.
For Tables 5 and S10 the paper report automatically reads the verified
[Sheet 2 measurements](../reproduction/paper/step_size_control/README.md)
included in the repository. Only Sheet 1 requires an external file.

```bash
python -m astropc report paper --measurements /path/to/Supplementary_Data_Sheet_1_Astro-PC.zip
python -m astropc report paper --measurements /path/to/Astro-PC-data
python -m astropc report returns --measurements /path/to/Astro-PC-data
```

The first two commands are alternatives. Each writes to `results/report/`.
Individual sections go to `results/report/sections/NAME/`. Choose a fresh
`--output` directory if you switch between the ZIP and the extracted folder.

The reader verifies the `astro-pc-supplement` manifest and checks schema version 1.
Data edition 2.5.2 contains 116 files including the guide, manifest and index. Its
SHA-256 is `8509b6a23f30075bcb2e46980094a53d3db613386790d01b8c5c9241e848c7d2`.
The replay entries in `manifest.csv` point to Table 6, Section 5.4.2
of the article (Table 5 in the archive). All 113 data files are identical
to those in edition 2.5.1. Use Astro-PC v2.1 for that earlier archive.

Keep the extracted directory intact. The reader verifies each indexed file,
including all 570,740 CSV data rows and 20 replay schedules. A failed
verification stops the report before it publishes any derived files.

The analysis computes estimates from individual observations. It checks
16 numerical tables against `tables/` in Sheet 1 and two against the
bundled Sheet 2 data, for a total of 18. For example, `tables/table_09.csv`
in Sheet 1 corresponds to `table10.csv` in the paper report.
`index.html` opens the report. `reconstruction.json` identifies the
source, verified tables and generated files.
The same input format supports `report matched25`, `report mnist-ablations`,
`report mnist-curves`, `report returns`, `report depth`, `report xor` and
`report xor-smoothing`.

## XOR

Figure 3 uses coefficients proportional to `(k+1)^(-ρ)` for lags 0 through K,
normalized to sum to one. The unit step begins at index 2. Panel A varies
ρ over 0.25, 0.5, 0.85, 1.25, 2 and 4 at K = 2. Panel B varies K over
0, 1, 2, 4 and 8 at ρ = 0.85.

The diagnostic uses 1,000 train and 200 test examples, noise SD 0.2,
batch size 64, K = 2, ρ = 0.85, 50 inference steps and weight rate 0.075.
Panels 4A–B weight each pre-update minibatch metric by its number of examples.
The last minibatch has 40 examples. Tests use the epoch-end weights.
Panels 4C–D and 5A–C use centered 25-minibatch means within each layer
with truncated windows at the ends. Figure 4D subtracts one from effective
gain. Figure 5C displays only positive smoothed pressures on a log scale.
The removal limit leaves the pressure calculation active. Figure 5D sums
unsmoothed events per layer, including zeros for all 50 epochs. The reference
has 4, 1, 1 and 2 removals at epochs 3, 4, 6 and 8. Panels 4A–B use a CPU run.
Panels 4C–D and Figure 5 use a GPU run with the same settings. Local runs use their own
metrics and layer stream throughout.

For Figure S1, use K = 2, ρ = 0.85, weight rate 0.025, gain amplitude 0.5,
smoothing 0.25, 0.5 or 1, state coupling 0.5 and no pruning. Average the four
effective gains first. Then average the last 50 minibatches, requiring
at least ten observations. With minibatches numbered from 1, the three
curves peak at minibatches 67, 59 and 57 with rolling mean gains of 1.192,
1.187 and 1.157, respectively. They do not measure relaxation with a fixed input.
Use a fresh output directory for runs that previously used coupling 0.1.

### XOR inference budget

The 160-epoch study uses two 16-unit hidden layers, 256 train and 1,024
test examples, noise SD 0.3 and batch size 32. The budgets are 1, 2, 3,
5, 10 and 50 inference steps. Each seed runs PC, Full, Passive, NoMemory,
NoCoupling, NoLeak and NoPrune. The pilots are excluded from evaluation.
Check the training CE threshold at initialization and then after each update
until the first crossing or update 1,280. All runs train for 1,280 updates.
The same seven variants enter the distractor protocol. Recompute the
sweep from local logs with `report xor-sweep`.

Table S5 uses the 189,831 eligible windows and 96,000 controller ticks
in `xor/gradient_diagnostics/`. Compute per-seed rates before averaging.
An update with deletions is excluded and resets the gradient history.
For each tick after the first, compute the largest absolute change in
mismatch across layers. The sweep writes the observations as
`gradient_drift.csv.gz` and `mismatch_ticks.csv.gz`.

## MNIST controls

The preliminary memory calibration used seed 0, K in {1, 2, 4}, 50 epochs,
weight rate 0.025, gain scale 0.5 and coupling 0.1. Final test accuracy
selected K = 2. The test set therefore contributed to this choice.
The reference configuration uses weight rate 0.075, gain scale 0.25 and
coupling 0.5 when active. The hidden widths are 256, 256, 256 and 128. PC has
K = 0 and the controller off. The small early-learning subset uses 200
images per class and selection seed 20260711. Full training uses 938
updates per epoch with batch size 64.

Use `--seeds 0-1` for a short control selection, keeping the same selection
for its prerequisites. Curvature uses direction seed 1729 and a batch of 64.
Confidence, pruning and replay comparisons require at least two recipients.
Pruning requires Linux or WSL with `fork`. Replay pairs recipient s with
donor 1000 + s. The commands `report replay-traces` and `report replay-fgsm`
summarize the full five-recipient study. Switching deletion schedules changes
the timing, number and identity of removed weights together.

## MNIST learning-rate study

Tables 5 and S10 compare the contribution of each mechanism at the original
learning rate and at a rate selected for PC. To regenerate just these tables
from the [bundled Sheet 2 measurements](../reproduction/paper/step_size_control/README.md)
without training or downloading MNIST, run

```bash
python -m astropc report mnist-step-size
```

The tables are in `results/report/sections/mnist-step-size/`. To train the
study on CPU and then repeat the analysis from those local measurements, use
a fresh experiment directory. The second command is optional.

```bash
python -m astropc run mnist-step-size --workers 8 --output results/experiments/mnist-step-size
python -m astropc report mnist-step-size --input results/experiments/mnist-step-size
```

`run paper --output DIR` runs the same study in `DIR/mnist-step-size/`.
To add the experiment to an older study, pass that subdirectory as the
standalone training destination, then run
`report paper --input DIR --output DIR/report-revised` to keep the previous
report and its original table numbering.
The training command writes the initial comparison to `base/`, the
follow-up to `followup/` and both tables to the experiment directory.
The seeds and configurations are fixed. Each worker uses one CPU thread.

### Rate selection and paired evaluation

Training uses the same 2,000 images as Table 4. For validation, draw 150
other training images per digit without replacement in digit order with
NumPy's `default_rng(7)`. Train PC alone at 0.075, 0.1125, 0.15, 0.225,
0.30, 0.45, 0.60 and 0.90 with seeds 1000–1007. These 64 pilot fits vary
the common learning rate for weights and biases. The inference step size
stays at 0.025. Select the lowest mean validation cross-entropy at update
96, requiring eight finite results per eligible rate. Break ties in favor
of the smaller rate. The archived runs selected 0.45. Fresh runs repeat
the selection before evaluating the 10,000 test images.

| Configuration | Original rate (0.075) | Selected rate |
|---|---|---|
| PC | A | D |
| PC with fractional memory | B | E |
| Astro-PC without pruning | H | F |
| Astro-PC | C | G |

The first comparison covered A–G (175 fits). An exploratory follow-up added
H (25 fits) to isolate the effect of gain modulation at 0.075. Each seed
from 0 to 24 uses the same initialization and minibatch order across all
eight configurations. Each fit runs for three epochs of 32 updates with
50 inference steps per update. The 1,600 records cover the training and
test sets at updates 0, 32, 64 and 96.

`table5.csv` summarizes test accuracy and training cross-entropy.
`table_s10.csv` shows how test accuracy changes with each added component
and compares full Astro-PC with PC at each rate. Differences are in percentage points
with pointwise 95% paired t intervals conditional on the split and selected
rate. In Sheet 2, A and C matched a separate reference run on the same CPU
at all 400 checkpoints. Mean Astro-PC test accuracy was 82.5320% in C and
82.5324% in Table 4. All learning-rate contrasts use the paired runs from
this study.

## Switching and paired statistics

A single seed still uses clean → Gaussian noise → motion blur → pixelation
→ brightness, repeated three times. Each of the 15 blocks trains for two
epochs and evaluates all five contexts. Both budgets supply 75 observations
per method and seed. The 512-image subset uses selection seeds 941123 and
942123 for train and test. Each block contains 1,876 updates at 60,000
images and 16 at 512. The larger panel contains the six cumulative
configurations and the passive control. The smaller panel contains PC,
Astro-PC and the passive control. Use active coupling 0.5 in both.
With 25 seeds per configuration, there are 175 and 75 runs respectively.
The supplement supplies the 18,750 evaluations in
`mnist/switching/evaluations.csv`.

For the 60,000-image switching protocol, the Gaussian context uses
`34000 + seed + position` in training and
`1000000 + 10000 * seed + position` in evaluation. Positions are zero-based
within each split. For seeds 0–24, the training range is 34000–94023 and
the evaluation range is 1000000–1249999. Each model sees the same test
noise for a given seed and position on all visits. Training, subset
selection, static MNIST and the fixed 512-image panel are unchanged.

Each run records the evaluation rule in `context_manifest.json` under
`context_info.gaussian_noise.test_noise_seed`. Use a fresh directory for
the 60,000-image runs and their ablations. The data sheet records the same
test rule in `mnist/switching/protocol.json` under `switch60000.noise_test`.
The reader verifies the rule before computing the paired statistics.

```bash
python -m astropc run mnist-switching --seeds 0 --original --output results/experiments/one-seed --plan --verbose
python -m astropc run mnist-switching-small --seeds 0 --output results/experiments/one-seed --plan
```

### Run the switching panels

The default `run mnist-switching` trains PC, Astro-PC and passive for 25 seeds
(75 runs). Add `--variants all` to include the four intermediate ablations
in the same seed directories (175 runs). Use a fresh directory. To reproduce
both switching budgets and then rebuild Figure 6 and Table S2, run

```bash
python -m astropc run mnist-switching --seeds 0-24 --variants all --output results/switching
python -m astropc run mnist-switching-small --seeds 0-24 --output results/switching
python -m astropc report returns --input results/switching
```

The [full study queues](#mnist-ablations) store the same 175 full-data runs
in two groups of 75 and 100. Choose one layout per seed. The local reports
accept both layouts and check the entire 15-by-5 grid for every recorded
model before selecting the requested comparisons. A second source for an
ablation already in the seven-model grid is rejected. Keep the standalone
seven-model study separate from the training queues.

### Read a consolidated export

Use `--measurements` with the complete ZIP or extracted `Astro-PC-data`
for the published observations. For your own measurements, `report returns
--input DIR` also accepts one `all25.csv` or `evaluations.csv` together with
`protocol.json` in DIR. Keep consolidated exports separate from run folders.
Each row identifies the budget (`stage`), seed, model, block, trained and
evaluated context, accuracy, loss and coupling (`off` or `0.5`). The report
identifies missing methods by seed and marks incomplete panels as partial.

At export time, record the SHA-256 of the exact CSV bytes in
`evaluations_sha256` and include the noise rules for each budget present.
The following example shows the required fields for both budgets.

```json
{
  "evaluations_sha256": "<64 lowercase hexadecimal digits>",
  "switch60000": {
    "noise_train": "seed + 34000 + position",
    "noise_test": "1000000 + 10000 * seed + position"
  },
  "switch512": {
    "noise_train": "941123 + 34000 + position",
    "noise_test": "942123 + 34000 + position"
  }
}
```

The reader rejects missing metadata, incompatible seed rules and a mismatched
digest. A local digest binds the export to the declared protocol. Only record
rules verified from the original runs. If an older CSV has no such evidence,
use the original run directories or the verified data sheet.

### Paired statistics

Compute the following differences in percentage points within
each run before comparing identical seeds.

| Metric | Definition |
|---|---|
| `mean_final_forgetting_pp` | Mean over five contexts of the maximum across all blocks including block 15 minus final accuracy |
| `mean_off_context_event_forgetting_pp` | Mean of 56 nonnegative drops from the best earlier accuracy for the four other contexts across 14 transitions. Improvements above the peak contribute zero |
| `mean_other_context_drop_pp` | Mean signed previous minus current accuracy for those 56 events. Improvements contribute negative values |
| `mean_entered_context_change_pp` | Mean signed current minus previous accuracy for the entered context over 14 transitions |

Table 9 gives means and sample SDs for three methods and seven endpoints.
For Table 10, each budget forms a family of 12 comparisons against PC or
passive. Adjust the two-sided paired t tests and exact sign flips separately
with Holm. Figure 6 uses pointwise 95% paired t intervals for ten returns
and three cycles of pixelation per seed. The three positions within a cycle
are the ends of the motion blur, pixelation and brightness blocks.

For Table S2, the change between visits is accuracy immediately before
returning minus accuracy at the end of the previous visit, averaged within
seed. `per_seed.csv` stores endpoints and `contrasts.csv` stores paired
differences with 95% Student intervals, exact sign flips and Holm corrections.
Table 11 retains the planned 12 slots for Holm correction. Nine contrasts
have 25 pairs. The five passive static and FGSM pairs never fill the other
three slots. The 25-pair Figure S2 shows online training and epoch-end test
accuracy and cross-entropy, each with one sample SD. Frozen training CE
in Table 4 is evaluated separately.

## MNIST ablations

`run mnist-experiments` runs the seven main stages as a queue, including the
three main full-data switching methods. Follow it with `run mnist-ablations`
for the four intermediate methods across static, FGSM and full switching,
then `run mnist-passive` for the five-seed static and FGSM controls.

```bash
python -m astropc run mnist-experiments --output results/experiments
python -m astropc run mnist-ablations --output results/experiments
python -m astropc run mnist-passive --output results/experiments
```

Use `report mnist-ablations --input DIR` to rebuild Table 12 and 30 paired
contrasts when all variants are present. The standalone command retains the
Sheet 1 filename `table11.csv`. Holm adjustment covers the 30
contrasts separately for each test type. Comparisons spanning computing
environments have limited attribution to the mechanism.
See [validation and queue checks](../reproduction/experiments/README.md).

## MNIST depth study

Train up to 50 epochs on 60,000 images, using 50 inference steps and FP32.
The last hidden layer has 128 units and each earlier layer has 256. Within
a seed, initialization is paired across methods and sample order is shared
across depths. The 200 outcomes in `mnist/depth/runs.csv` include each
combination of depth, seed and method once. The corresponding epoch
records stop at the last complete epoch.

```bash
python -m astropc run depth
python -m astropc report depth
```

Both commands use the same local study in `--output`. A completed run is
reused only after its protocol, source, initialization and sample order
have been checked. The four-layer runs record those checks independently
of the static MNIST experiment. Use `report depth --measurements` with the
Frontiers data sheet to reproduce the article.

`table_s9.csv` counts known paired outcomes, including divergences.
Only paired survivors contribute to epoch-50 means and sample SDs.
`mcnemar.json` reports the two-sided exact test on discordant
pairs at depth 8. The reference has 18 paired survivors, two joint failures
and four PC-only versus one Astro-PC-only failure (p = 0.375).

### Numerical divergence

A non-finite essential metric is recorded in `divergence.json`. The depth
launcher continues independent fits and returns exit code 3 after analysis.
Pending or interrupted outcomes are reported separately and never imputed.
