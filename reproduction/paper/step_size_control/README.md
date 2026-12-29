# MNIST learning rate and component comparisons

To rebuild **Table 5 and Supplementary Table S10** from these measurements
without retraining, run the following command from the repository root.

```bash
python -m astropc report mnist-step-size
```

Find `table5.csv` and `table_s10.csv` in `results/report/sections/mnist-step-size/`.
See the [experiment guide](../../../docs/experiments.md#mnist-learning-rate-study)
for training and analysis details.

## Reading the results

The [64 PC pilot runs](base/pilot.csv) used seeds 1000–1007 to compare eight
rates on 1,500 validation images. The [selected rate](base/selection.json)
was 0.45. The [indices](base/indices.npz) are zero-based positions in the
MNIST training set for the 2,000 training and 1,500 validation images.

| Method | Original rate 0.075 | Selected rate 0.45 |
|---|---|---|
| PC | A | D |
| PC with fractional memory | B | E |
| Astro-PC without pruning | H | F |
| Astro-PC | C | G |

* **Table 5** uses [means by arm](followup/mean_by_arm.csv). The
  [combined measurements](followup/metrics_A_to_H.csv) join the
  [initial seven arms](base/metrics.csv) and [follow-up arm H](followup/metrics_H.csv).
  They cover seeds 0–24, train and test splits, and updates 0, 32, 64 and 96.
  Raw accuracy is a fraction. Summaries give percentages.
* **Table S10** uses `test_accuracy_pp` in the [initial contrasts](base/paired_contrasts.csv)
  and [follow-up contrasts](followup/paired_contrasts.csv). Read B−A, H−B,
  C−H and C−A at 0.075, and E−D, F−E, G−F and G−D at 0.45.
  Differences and pointwise 95% paired *t* intervals are in percentage points.
* The [pairing checks](followup/pairing_checks.csv) cover initialization,
  minibatch order and agreement between C and H before pruning. The 100
  [initial](base/traces/) and [follow-up](followup/traces/) traces record
  gains for each of 96 updates and five layers. C and G also record removals.

## Provenance

All 122 files under `base/`, `followup/` and `provenance/` match the corresponding
files in Supplementary Data Sheet 2 byte for byte. The [manifest](manifest.csv)
retains their file sizes, CSV row counts and SHA-256 digests. The original
archive `Supplementary_Data_Sheet_2_Astro-PC.zip` has SHA-256
`59b682e008948f5c9d3ad0e00be74d5e7c3cd8ef4a2c1ac39d7b10bf5fea5ad3`.

The [local check](provenance/local_reference_check.json) matched all 400
measurements for A and C and all 25 C traces against an independent run of
the reference trainer on the same machine. The [historical check](provenance/reference_check.json)
exceeded numerical tolerances at some checkpoints. Mean Astro-PC test
accuracy was 82.5320% here and 82.5324% in Table 4. All paired comparisons
above use the new measurements.

The [source hashes](provenance/source_manifest.json) identify files at the
time of the initial runs. The `base` field of [the H protocol](followup/protocol_H.json)
records the original run name. Its `base_metrics_sha256` identifies the
archived [base measurements](base/metrics.csv) independently of that name.
