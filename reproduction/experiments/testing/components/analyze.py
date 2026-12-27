"""Summarize the matched runs. Inference is over independent random seeds."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import binomtest, t

from probe import VARIANTS, save_csv


METRICS = ("train_ce", "train_acc", "test_ce", "test_acc", "first_drive_rms",
           "first_weight_shift_rms", "filtered_to_raw_norm",
           "mean_gain", "mean_received_leak", "pruned_count")


def contrasts(a, b, description, metric="train_ce"):
    if set(a) != set(b) or len(a) < 2:
        raise ValueError("At least two complete seed pairs required per contrast")
    d = np.array([float(a[s][metric]) - float(b[s][metric]) for s in sorted(a)])
    nonzero = d[d != 0]
    p = binomtest(sum(nonzero > 0), len(nonzero), p=0.5).pvalue if len(nonzero) else 1.0
    half_width = t.ppf(.975, len(d)-1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(contrast=description, n=len(d), mean_diff=d.mean(),
                ci95_lo=d.mean()-half_width, ci95_hi=d.mean()+half_width,
                median_diff=np.median(d), n_positive=sum(d>0), n_negative=sum(d<0),
                n_ties=sum(d==0), sign_p=p)


def holm(rows):
    running = 0.
    for rank, row in enumerate(sorted(rows, key=lambda r: r["sign_p"])):
        running = max(running, (len(rows)-rank)*row["sign_p"])
        row["holm_p"] = min(1., running)


def analyze(path):
    indexed = defaultdict(dict)
    with (path/"seed_metrics.csv").open() as f:
        for row in csv.DictReader(f):
            group = indexed[int(row["steps"]), row["variant"]]
            seed = int(row["seed"])
            if seed in group:
                raise ValueError("Duplicate seed / budget / variant")
            group[seed] = row
    reference_seeds = set(next(iter(indexed.values())))
    budgets = sorted({k[0] for k in indexed})
    if any(set(indexed[n,v]) != reference_seeds for n in budgets for v in VARIANTS):
        raise ValueError("Incomplete matched seed design")
    summaries, tests = [], []
    for n in budgets:
        for v in VARIANTS:
            group = list(indexed[n, v].values())
            summary = dict(steps=n, variant=v, n=len(group))
            for col in METRICS:
                values = [float(r[col]) for r in group]
                summary[col+"_mean"] = mean(values)
                summary[col+"_sd"] = stdev(values)
            summaries.append(summary)
            if v != "Full":
                tests.append(contrasts(indexed[n,"Full"], indexed[n,v], f"{n}: Full minus {v}"))
    if 1 in budgets and 50 in budgets:
        tests.append(contrasts(indexed[1,"PC"], indexed[50,"PC"], "PC: 1 minus 50 steps"))
    holm(tests)
    save_csv(path/"group_summary.csv", summaries)
    save_csv(path/"contrasts.csv", tests)
    for row in tests:
        print(f"{row['contrast']:>26}  {row['mean_diff']:+.6f}  "
              f"[{row['ci95_lo']:+.6f}, {row['ci95_hi']:+.6f}]  "
              f"adjusted sign p={row['holm_p']:.6f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", nargs="?", type=Path, default=Path("results"))
    analyze(p.parse_args().directory)
