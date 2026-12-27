# MNIST experiments

Run from the repository root in a [CUDA environment](../../docs/experiments.md#environments-and-data).
Use one launcher per queue. The [experiment guide](../../docs/experiments.md#paper-map)
also lists individual commands for each stage.

## Validation

Static and switching MNIST runs use state coupling **0.5** wherever
coupling is enabled. Both switching budgets and the cumulative ablations
follow this setting.

```bash
python -m astropc validate
python -m astropc validate --status
```

Validation stores its receipts under `results/validation/mnist/`.
The launcher uses the optimized implementation when a local validation
receipt matches the GPU, driver, runtime and source files. Otherwise it
uses the pinned reference implementation. Repeat validation after changing
the environment. Use `--original` to change only the implementation. Active coupling stays at 0.5.
The 512-image panel runs on CPU. The 60,000-image panel uses CUDA.

## Training and evaluation

```bash
python -m astropc run mnist-experiments --plan
python -m astropc run mnist-experiments
python -m astropc run mnist-ablations
```

The main queue has 175 tasks across seeds 0–24. Each seed covers two
short training protocols, static training, FGSM, fixed-weight evaluation
and two context-switching protocols. The ablation queue adds 300 tasks
for four intermediate variants. To run part of a queue, append a selection
such as `--seeds 0-2,7`. Use the same selection when checking results.

The main queue writes to `results/experiments/`. The ablation queue uses
`results/experiments/ablations/`. In each queue, `progress.txt` tracks the run
and `environment.json` records the machine and software. Each task has a
`tasks/KEY/` directory for attempts, logs and its `completed.json` receipt.
The corresponding `archives/KEY.zip` contains the accepted results.

Use a fresh output directory for queues created with the new file names.
Keep earlier queues intact and use the version that created them to resume.
Local reports recompute paired statistics from the accepted observations.

## Check results

```bash
python -m astropc status mnist-experiments
python -m astropc audit mnist-experiments
python -m astropc audit mnist-ablations --comparators results/experiments
python -m astropc report mnist-ablations --input results/experiments
```

`audit` verifies coverage, metadata and checksums without writing files.
Use `--results DIR` for another queue or `--archive FILE.zip` for a single task.
