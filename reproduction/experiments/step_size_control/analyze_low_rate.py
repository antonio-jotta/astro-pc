"""Validate and analyze arm H alongside the original Experiment B conditions.

H-B adds the controller (including state coupling and leakage) with memory held
fixed. C-H then enables pruning. Rate interactions use the same paired seeds.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np

from analyze import (METRICS, SEEDS, SIZES, STEPS, adjust_holm, endpoint, load_metrics,
                     paired_summary, write_csv)

EFFECTS = {"H-B": ("H", "B"), "C-H": ("C", "H"), "H-A": ("H", "A"),
           "(H-B)-(F-E)": ("H", "B", "F", "E"), "(C-H)-(G-F)": ("C", "H", "G", "F")}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def validate(base, out):
    meta = json.loads((out / "protocol_H.json").read_text())
    original = base / "metrics.csv"
    if hashlib.sha256(original.read_bytes()).hexdigest() != meta["base_metrics_sha256"]:
        raise ValueError("Original Experiment B metrics changed")
    rate = json.loads((base / "selection.json").read_text())["selected_rate"]
    records, rates, arms = load_metrics(original, rate)
    previous = read_csv(original)
    hashes = {(int(r["seed"]), int(r["updates"])): (r["init_sha256"], r["order_sha256"])
              for r in previous}
    new = read_csv(out / "metrics_H.csv")
    if len(new) != len(SEEDS)*len(STEPS)*len(SIZES):
        raise ValueError("Expected 200 H records")
    for row in new:
        seed, step, split = int(row["seed"]), int(row["updates"]), row["split"]
        key = ("H", seed, step, split)
        if (row["arm"] != "H" or key in records or int(row["n"]) != SIZES[split]
                or hashes[seed, step] != (row["init_sha256"], row["order_sha256"])):
            raise ValueError(f"Unmatched or duplicate row {key}")
        r = {k: float(row[k]) for k in ("rate", "accuracy", "ce", "mean_gain", "removed")}
        count = r["accuracy"] * SIZES[split]
        if (not all(map(math.isfinite, r.values())) or r["ce"] < 0 or r["mean_gain"] <= 0
                or r["rate"] != 0.075 or r["removed"] or not 0 <= r["accuracy"] <= 1
                or abs(count - round(count)) > 1e-6):
            raise ValueError(f"Invalid measurement {key}")
        records[key] = r

    audit = []
    for s in SEEDS:
        with np.load(out / "traces" / f"H-{s:02}.npz") as h, np.load(base / "traces" / f"C-{s:02}.npz") as c:
            first = int(c["removals"][:, 0].min())
            gains = h["gains"]
            if (gains.shape != (96, 5) or "removals" in h or not np.isfinite(gains).all()
                    or not np.array_equal(gains[:first-1], c["gains"][:first-1])):
                raise ValueError(f"Gain mismatch before pruning for seed {s}")
        for step in STEPS:
            mean = float(gains[:step].mean(dtype=np.float64)) if step else 1.0
            for split in SIZES:
                r = records["H", s, step, split]
                if not math.isclose(r["mean_gain"], mean, abs_tol=1e-8):
                    raise ValueError(f"Incorrect mean gain for H seed {s} at {step}")
                if step < first and r != records["C", s, step, split]:
                    raise ValueError(f"Difference before first pruning for seed {s} at {step}")
        audit.append(dict(seed=s, first_pruning_C=first, matched_before_pruning=True,
                          paired_initialization_and_order=True, removed_H=0))
    write_csv(out / "pairing_checks.csv", audit)
    write_csv(out / "metrics_A_to_H.csv", previous + new)
    rates["H"] = 0.075
    return records, rates, arms + ("H",)


def analyze(base, out):
    records, rates, arms = validate(base, out)
    endpoints = {(a, s): endpoint(records, a, s) for a in arms for s in SEEDS}
    means, learning, contrasts, differences = [], [], [], []
    for a in arms:
        row = dict(arm=a, rate=rates[a], n_seeds=len(SEEDS))
        for k in endpoints[a, 0]:
            values = [endpoints[a, s][k] for s in SEEDS]
            row[k], row[k + "_sd"] = statistics.mean(values), statistics.stdev(values)
        means.append(row)
        for t in STEPS:
            for split in SIZES:
                group = [records[a, s, t, split] for s in SEEDS]
                learning.append(dict(arm=a, rate=rates[a], updates=t, split=split,
                                     accuracy_pct=100*statistics.mean(r["accuracy"] for r in group),
                                     ce=statistics.mean(r["ce"] for r in group)))

    family = "followup_accuracy_5"
    for label, terms in EFFECTS.items():
        values = {k.replace("_pct", "_pp"): [] for k in METRICS}
        for seed in SEEDS:
            for k, column in zip(METRICS, values.values()):
                delta = math.fsum(sign * endpoints[a, seed][k] for sign, a in zip((1,-1,-1,1), terms))
                column.append(round(delta, 10) if k.endswith("_pct") else delta)
            differences.append(dict(contrast=label, seed=seed, **{k:v[-1] for k,v in values.items()}))
        for k, col in values.items():
            contrasts.append(paired_summary(label, k, col, family))
    adjust_holm(contrasts, family)
    trajectory = []
    for step in STEPS[1:]:
        for split, key, metric in (("test", "accuracy", "test_accuracy_pp"),
                                   ("train", "ce", "train_ce"), ("test", "ce", "test_ce")):
            diff = [records["H", s, step, split][key] - records["B", s, step, split][key]
                    for s in SEEDS]
            if key == "accuracy":
                diff = [round(100*x, 10) for x in diff]
            trajectory.append(dict(updates=step, **paired_summary("H-B", metric, diff, "secondary")))
    write_csv(out / "controller_by_update.csv", trajectory)
    write_csv(out / "mean_by_arm.csv", means)
    write_csv(out / "learning_curves.csv", learning)
    write_csv(out / "paired_contrasts.csv", contrasts)
    write_csv(out / "paired_differences.csv", differences)
    print(f"Verified {len(SEEDS)} H fits, matching initializations, orders and pre-pruning results.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.base, args.output)
