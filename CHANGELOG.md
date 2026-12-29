# Changelog

## Unreleased

## v2.2 — 2026-12-29

### Reproduction

- Correct the 11 replay references in Supplementary Data Sheet 1 to
  Table 6, Section 5.4.2 of the article (Table 5 in the archive).
- Verify the updated guide and index in data edition 2.5.2. The 113 data
  files and all results are unchanged from edition 2.5.1.
- Retain the Windows CPU rounding checks introduced in v2.1 for all 25
  MNIST depth seeds. Training still requires the reference initialization.

## v2.1 — 2026-12-29

### Reproduction

- Include the MNIST learning-rate study in `run paper`. Use
  `run mnist-step-size` on CPU for just the 64 pilot fits and 200 evaluation
  fits, or `report mnist-step-size` for Tables 5 and S10 from the
  [bundled Sheet 2 measurements](reproduction/paper/step_size_control/README.md).
- Verify all 18 numerical tables with `report paper --measurements` and the
  external Sheet 1 ZIP or directory. Paper reports now number the original
  Tables 5–11 as 6–12. Standalone sections retain their Sheet 1 filenames.
  Local reports remain partial when the new study is absent.
- Fix Figure S1 to use state coupling 0.5 as in the main XOR diagnostic.
  Rebuild the three gain curves from Sheet 1 data edition 2.5.1 or run
  `run xor-smoothing` in a fresh directory. Earlier traces at 0.1 are incompatible.
- Verify all 25 MNIST depth initializations on CPU builds with separate
  FP32 multiply and add rounding, including Windows. Keep the published
  initialization and sample-order checks unchanged in training.

## v2.0 — 2026-12-27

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
