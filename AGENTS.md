# Agent instructions

Astro-PC is research code: results, checkpoints and validation receipts are
bound to exact source bytes. Read the [README](README.md), the
[source map](docs/architecture.md) and the [experiment guide](docs/experiments.md)
before changing behaviour. Keep changes small and state their effect on
existing results.

## Commands

Run everything from the repository root in the Python 3.10 environment from
the [installation instructions](README.md#installation). CUDA training uses a
[separate environment](docs/experiments.md#environments-and-data).

```bash
python -m astropc list                    # catalogue
python -m astropc status NAME             # progress, read-only
python -m astropc run NAME --plan         # design, inputs and blockers, read-only
python -B -m unittest discover -s tests   # regression suite
```

The suite starts a separate Python interpreter in the vendor directory
to check the pinned implementation. Set `ASTROPC_SHEET` to the external
data sheet ZIP or its extracted folder to test the full report.

`run`, `report` and `validate` write files, as does `--check`, which tests
CUDA before a queue starts. `list`, `status`, `audit` and `--plan` are read-only.
Never point a writing command at an active queue or at results you did not
create. Do not start long trainings or dataset downloads to check a change;
add a focused test instead. The suite runs on CPU and mocks CUDA;
`python -B tests/optimized_worker.py --cuda` covers CUDA Graphs. Passing
tests do not certify a machine: the launcher uses the optimized MNIST engine
only when a receipt from `python -m astropc validate` matches the hardware,
software and sources, and otherwise runs the original scripts.

## Invariants

- **Frozen reference.** Do not edit, reformat or re-encode anything under
  `reproduction/experiments/testing/`. It contains the pinned `2db791e`
  implementation in `training/vendor/` and is checked against
  `statistics/replicate/upstream_sha256.json`. The analysis source digests are in
  `reproduction/paper/sources.json`. Check the external Supplementary Data
  Sheet 1 against the digests in `astropc/analysis/measurements.py`.
- **Digests that gate reuse.** Treat edits to these files as protocol
  changes, including edits to messages or comments:
  - `reproduction/experiments/optimized_pc.py` and `worker.py` enter the
    validation fingerprint (`reproduction/experiments/validation.py`). After an
    edit, optimized MNIST runs need a new `python -m astropc validate`.
  - `reproduction/experiments/depth_mnist.py` binds MNIST depth checkpoints and
    curves to its SHA-256 after LF normalization.
- **Line endings.** Keep [.gitattributes](.gitattributes): package sources
  use LF and the frozen trees are stored byte for byte. Use tools that
  preserve bytes and newlines.
- **Catalogue.** [docs/EXPERIMENT_INVENTORY.csv](docs/EXPERIMENT_INVENTORY.csv)
  drives the CLI. The command name is the last word of `Command`
  (`astropc/registry.py`). Keep the README and guide tables consistent with it.
- **Language.** Use English for commands, documentation, messages, file
  names and report exports. Preserve the reference scripts byte for byte.
- **Training decisions.** Do not change initialization, minibatch order,
  hyperparameters or update rules as a side effect. Do not add clipping,
  NaN replacement or learning-rate adjustments. A non-finite essential
  metric is a terminal outcome of that run
  ([numerical divergence](docs/experiments.md#numerical-divergence),
  `astropc/divergence.py`). Do not catch a generic `ValueError` or
  `RuntimeError` as divergence. Software, CUDA, memory, file and provenance
  errors must stay visible.
- **Outputs.** `results/`, `data/`, checkpoints and logs are ignored by Git.
  Never commit, edit or delete measurements.

## Changes

- Add tests for new behaviour to the existing files in `tests/`. Keep them
  fast, on CPU and on synthetic data. Keep the data sheet test optional.
- Update the README and `docs/` when commands, outputs or behaviour change,
  and record the change under an `Unreleased` heading at the top of
  [CHANGELOG.md](CHANGELOG.md).
