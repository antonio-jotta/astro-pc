"""Summarize Experiment B at 96 updates, pairing models by training seed.

Run with --output DIR after training. The input is DIR/metrics.csv. Accuracy
means are percentages, differences are percentage points and CE is in nats
per image. The training CE area uses the four frozen Table 4 checkpoints.
Intervals are pointwise paired t intervals conditional on the selected rate.
"""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from scipy.stats import t


SEEDS = range(25)
STEPS = (0, 32, 64, 96)
SIZES = {"train": 2000, "test": 10000}
ARMS = tuple("ABCDEFG")
CONTRASTS = ("D-A", "B-A", "C-B", "C-A", "E-D", "F-E", "G-F", "G-E", "G-D")
METRICS = ("test_accuracy_pct", "train_accuracy_pct", "train_ce", "test_ce", "train_ce_auc")


def load_metrics(path, selected_rate):
    records, rates, pairing = {}, {}, {}
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        required = {"seed", "arm", "rate", "updates", "split", "n", "ce",
                    "accuracy", "mean_gain", "removed", "init_sha256", "order_sha256"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            key = arm, seed, step, split = (
                row["arm"], int(row["seed"]), int(row["updates"]), row["split"]
            )
            if key in records or arm not in ARMS or seed not in SEEDS or step not in STEPS:
                raise ValueError(f"Duplicate or unexpected record {key}")
            if split not in SIZES or int(row["n"]) != SIZES[split]:
                raise ValueError(f"Wrong split or sample size for {key}")
            pair = row["init_sha256"], row["order_sha256"]
            if not all(pair) or pairing.setdefault((seed, step), pair) != pair:
                raise ValueError(f"Initialization or minibatch order mismatch for {key}")
            values = {k: float(row[k]) for k in ("rate", "ce", "accuracy", "mean_gain", "removed")}
            if not all(map(math.isfinite, values.values())):
                raise ValueError(f"Nonfinite measurement for {key}")
            rate, removed = values["rate"], values["removed"]
            if rate <= 0 or rates.setdefault(arm, rate) != rate:
                raise ValueError(f"Invalid or inconsistent learning rate for {key}")
            if not 0 <= values["accuracy"] <= 1 or values["ce"] < 0:
                raise ValueError(f"Invalid accuracy fraction or cross-entropy for {key}")
            correct = values["accuracy"] * SIZES[split]
            if abs(correct - round(correct)) > 1e-6:
                raise ValueError(f"Fractional number of correct predictions for {key}")
            if removed < 0 or not removed.is_integer() or values["mean_gain"] <= 0:
                raise ValueError(f"Invalid pruning count or gain for {key}")
            records[key] = values

    for arm in ARMS:
        for seed in SEEDS:
            previous = 0
            for step in STEPS:
                for split in SIZES:
                    key = arm, seed, step, split
                    if key not in records:
                        raise ValueError(f"Missing record {key}")
                    row = records[key]
                    if not step:
                        initial = records["A", seed, 0, split]
                        if any(row[k] != initial[k] for k in ("ce", "accuracy")):
                            raise ValueError(f"Unmatched initial evaluation for {key}")
                    if (not step or arm[0] not in "CG") and row["removed"] != 0:
                        raise ValueError(f"Unexpected pruning for {key}")
                    if (not step or arm[0] in "ABDE") and row["mean_gain"] != 1:
                        raise ValueError(f"Expected unit gain for {key}")
                train, test = (records[arm, seed, step, s] for s in ("train", "test"))
                if any(train[k] != test[k] for k in ("removed", "mean_gain")):
                    raise ValueError(f"Inconsistent diagnostics at {(arm, seed, step)}")
                if train["removed"] < previous:
                    raise ValueError(f"Decreasing pruning count at {(arm, seed, step)}")
                previous = train["removed"]
    for arm in ARMS:
        expected = 0.075 if arm in "ABC" else selected_rate
        if not math.isclose(rates[arm], expected, rel_tol=1e-12):
            raise ValueError(f"Wrong rate for {arm}: expected {expected}, got {rates[arm]}")
    return records, rates, ARMS


def endpoint(records, arm, seed):
    train, test = (records[arm, seed, 96, s] for s in ("train", "test"))
    losses = [records[arm, seed, step, "train"]["ce"] for step in STEPS]
    area = sum((b - a) * (x + y) / 2 for a, b, x, y in zip(STEPS, STEPS[1:], losses, losses[1:]))
    return dict(test_accuracy_pct=100 * test["accuracy"], train_accuracy_pct=100 * train["accuracy"],
                train_ce=train["ce"], test_ce=test["ce"], train_ce_auc=area,
                mean_gain=train["mean_gain"], removed=train["removed"])


def paired_summary(name, metric, delta, family):
    n = len(delta)
    mean, sd = statistics.mean(delta), statistics.stdev(delta)
    se = sd / math.sqrt(n)
    radius = t.ppf(0.975, n - 1) * se
    higher_is_better = metric.endswith("_pp")
    wins = sum(d > 0 if higher_is_better else d < 0 for d in delta)
    ties = delta.count(0)
    return dict(contrast=name, metric=metric, n_pairs=n, mean_diff=mean, sd_diff=sd,
                ci95_low=mean-radius, ci95_high=mean+radius, wins=wins, ties=ties,
                losses=n-wins-ties, p_t=2*t.sf(abs(mean)/se, n-1) if se else None,
                p_holm=None, family=family if metric == "test_accuracy_pp" else "secondary")


def adjust_holm(rows, family):
    """Keep the original family size even if a constant difference has no t test."""
    group = [r for r in rows if r["family"] == family]
    ordered = sorted((r for r in group if r["p_t"] is not None), key=lambda r: r["p_t"])
    adjusted = 0.0
    for i, row in enumerate(ordered):
        adjusted = max(adjusted, (len(group) - i) * row["p_t"])
        row["p_holm"] = min(1.0, adjusted)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(output):
    selected = json.loads((output / "selection.json").read_text())["selected_rate"]
    records, rates, arms = load_metrics(output / "metrics.csv", selected)
    endpoints = {(a, s): endpoint(records, a, s) for a in arms for s in SEEDS}
    means = []
    for arm in arms:
        values = {key: [endpoints[arm, s][key] for s in SEEDS] for key in endpoints[arm, 0]}
        row = dict(arm=arm, rate=rates[arm], n_seeds=len(SEEDS))
        row.update({k: statistics.mean(v) for k, v in values.items()})
        row.update({k + "_sd": statistics.stdev(v) for k, v in values.items()})
        means.append(row)

    contrasts, differences = [], []
    for name in CONTRASTS:
        left, right = name.split("-")
        deltas = {key.replace("_pct", "_pp"): [
            endpoints[left, seed][key] - endpoints[right, seed][key] for seed in SEEDS
        ] for key in METRICS}
        for seed in SEEDS:
            differences.append(dict(contrast=name, seed=seed, **{k: v[seed] for k, v in deltas.items()}))
        for metric, delta in deltas.items():
            contrasts.append(paired_summary(name, metric, delta, "primary_accuracy_9"))
    adjust_holm(contrasts, "primary_accuracy_9")
    write_csv(output / "mean_by_arm.csv", means)
    write_csv(output / "paired_contrasts.csv", contrasts)
    write_csv(output / "paired_differences.csv", differences)
    print(f"Validated {len(arms)} arms with {len(SEEDS)} paired seeds and {len(records)} measurements.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory containing metrics.csv")
    analyze(parser.parse_args().output)
