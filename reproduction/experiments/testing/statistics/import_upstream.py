"""Convert the original Astro-PC experiment CSVs to one row per seed, model and endpoint.

Example:
    python import_upstream.py --static corrupted_mnist_raw_results.csv \
        --fgsm fgsm_mnist_raw_results.csv --context context_eval_metrics.csv \
        --out seed_metrics.csv
See --help. Percentage-point endpoints convert the upstream [0, 1] accuracy once.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

CONTEXTS = ("clean", "gaussian_noise", "motion_blur", "pixelation", "brightness")
EPSILONS = (0, 1, 2, 3, 4, 5)  # hundredths of a raw pixel unit


def accuracy(row):
    value = float(row["test_acc"])
    if not 0 <= value <= 1:
        raise ValueError("test_acc must be a finite fraction in [0, 1]")
    return 100 * value


def loss(row):
    value = float(row["test_loss"])
    if not math.isfinite(value) or value < 0:
        raise ValueError("test_loss must be finite and nonnegative")
    return value


def index_rows(rows, key, expected):
    result = {}
    for row in rows:
        k = key(row)
        if k in result:
            raise ValueError(f"duplicate observation for {k!r}")
        result[k] = row
    if set(result) != set(expected):
        raise ValueError(f"expected exactly {list(expected)}, got {list(result)}")
    return result


def static_endpoints(rows):
    records = index_rows(rows, lambda r: r["corruption"], CONTEXTS)
    result = {f"{c}_accuracy_pp": accuracy(records[c]) for c in CONTEXTS}
    result["mean_corrupted_accuracy_pp"] = fmean(accuracy(records[c]) for c in CONTEXTS if c != "clean")
    return result


def epsilon_key(row):
    x = float(row["epsilon"]) * 100
    if not math.isfinite(x) or abs(x - round(x)) > 1e-8:
        raise ValueError(f"unexpected epsilon {row['epsilon']!r}")
    return round(x)


def fgsm_endpoints(rows):
    records = index_rows(rows, epsilon_key, EPSILONS)
    result = {}
    for e, row in records.items():
        result[f"fgsm_ce_{e:03}"] = loss(row)
        result[f"fgsm_accuracy_{e:03}_pp"] = accuracy(row)
    return result


def context_endpoints(rows):
    """Require all 15 blocks and five test conditions of the published schedule."""
    schedule = CONTEXTS * 3
    records = index_rows(rows, lambda r: (int(r["block_index"]), r["eval_context"]),
                         [(b, c) for b in range(1, len(schedule) + 1) for c in CONTEXTS])
    trace = defaultdict(list)
    adaptation, other_drop, event_forgetting = [], [], []
    for b, trained in enumerate(schedule, start=1):
        block_drops = []
        for c in CONTEXTS:
            row = records[b, c]
            if row["trained_context"] != trained:
                raise ValueError(f"unexpected trained_context at block {b}")
            current = accuracy(row)
            if trace[c]:
                if c == trained:
                    adaptation.append(current - trace[c][-1])
                else:
                    block_drops.append(trace[c][-1] - current)
                    event_forgetting.append(max(0, max(trace[c]) - current))
            trace[c].append(current)
        if block_drops:
            other_drop.append(fmean(block_drops))
    result = {f"final_{c}_accuracy_pp": values[-1] for c, values in trace.items()}
    result.update(
        final_mean_accuracy_pp=fmean(values[-1] for values in trace.values()),
        final_worst_accuracy_pp=min(values[-1] for values in trace.values()),
        mean_final_forgetting_pp=fmean(max(0, max(values[:-1]) - values[-1]) for values in trace.values()),
        mean_off_context_event_forgetting_pp=fmean(event_forgetting),
        mean_entered_context_change_pp=fmean(adaptation),
        mean_other_context_drop_pp=fmean(other_drop),
    )
    return result


def read_groups(path):
    groups = defaultdict(list)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            groups[int(row["seed"]), row["model_name"]].append(row)
    if not groups:
        raise ValueError(f"{path} is empty")
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--static", type=Path)
    p.add_argument("--fgsm", type=Path)
    p.add_argument("--context", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sources = ((args.static, static_endpoints), (args.fgsm, fgsm_endpoints), (args.context, context_endpoints))
    output = []
    for path, compute in sources:
        if path is None:
            continue
        if path.resolve() == args.out.resolve():
            p.error("Use a distinct output path.")
        for (seed, model), rows in sorted(read_groups(path).items()):
            try:
                values = compute(rows)
            except (ValueError, KeyError) as err:
                raise ValueError(f"{path}, seed {seed}, {model}: {err}") from err
            output.extend((seed, model, metric, value) for metric, value in values.items())
    if not output:
        p.error("Supply at least one upstream CSV.")
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "model", "metric", "value"])
        writer.writerows(sorted(output))


if __name__ == "__main__":
    main()
