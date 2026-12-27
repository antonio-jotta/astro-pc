# Changelog

## Unreleased

### Reproduction

- Document the 75 default full-data switching runs and the 175 runs with
  `--variants all`. Local reports now validate seven-model grids alongside
  the separate main and ablation queues and reject duplicate measurements.
- Require the CSV checksum and noise rules in `protocol.json` for local
  switching exports. The supplementary ZIP uses its own verified manifest.
- Update the supplementary data checksums for all 175 full-data switching
  runs and verify the Gaussian test seed formula before analysis.

- Use `reproduction/experiments/` for the runners and `run mnist-experiments`
  for the seven main MNIST stages. Queue files and analysis exports use
  English names. Start new queues in a fresh directory.
- Store training runs under `results/experiments/`, supplementary reports
  under `results/report/` and local validation under `results/validation/`.
- Run the full study with `python -m astropc run paper`. Rebuild its offline
  HTML report with `report paper --input DIR`, or use `--measurements` to
  verify the 16 numerical tables against Frontiers Supplementary Data Sheet 1.
  The data sheet is distributed separately.
- Use independent Gaussian noise for training and evaluation in 60,000-image
  MNIST switching. Start a fresh run for this protocol. The 512-image panel
  is unchanged. See the [seed rules](docs/experiments.md#switching-and-paired-statistics).
- Check report dependencies before a full run and prevent concurrent
  launches from writing to the same study directory.

### Scope

- Keep the XOR and MNIST protocols in the [experiment guide](docs/experiments.md).
  Remove exploratory tabular studies, duplicate MNIST launchers and embedded
  measurements. The paper commands use the bundled reference implementation.
- Direct calls to the MNIST queue now default to seeds 0–24, matching
  the public commands. Use `--seeds` to select a smaller set.
- The CLI now always uses the bundled experiment scripts. The undocumented
  `--paper-root`, `--testing` and `--fast` options have been removed.
- Use `--output DIR` for local depth studies. Use the data sheet to
  reproduce Table S9 without training.
