#!/usr/bin/env python3
"""Seed-paired statistical summaries for the Astro-PC revision."""
import argparse
import csv
import itertools
import math
import statistics
from pathlib import Path

from scipy.stats import t


HERE = Path(__file__).resolve().parent


def rows(path, required):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected columns {', '.join(required)}")
        return list(reader)


def number(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"Expected a finite number, got {value}")
    return x


def holm(ps):
    """Holm step-down adjusted p values in input order."""
    out = [1.0] * len(ps)
    highest = 0.0
    for rank, idx in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        highest = max(highest, min(1.0, (len(ps) - rank) * ps[idx]))
        out[idx] = highest
    return out


def main_plan(path):
    cols = ("metric", "treatment", "comparator")
    plan = rows(path, cols)
    keys = [tuple(row[k] for k in cols) for row in plan]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("The plan must contain unique contrasts")
    if any(a == b or not all((metric, a, b)) for metric, a, b in keys):
        raise ValueError("Each contrast needs two different models and a metric")
    return keys


def summary_bounds(a, b):
    n = int(a["n"])
    if n < 2 or n != int(b["n"]):
        raise ValueError("Marginals must refer to the same paired sample of n >= 2")
    mean_a, mean_b = number(a["mean"]), number(b["mean"])
    sd_a, sd_b = number(a["sample_sd"]), number(b["sample_sd"])
    ua, ub = number(a["rounding_unit"]), number(b["rounding_unit"])
    if min(sd_a, sd_b, ua, ub) < 0:
        raise ValueError("Invalid rounding precision or sample SD")
    rounding = (ua + ub) / 2
    # With correlation as low as -1 the paired SD can be as large as s_a+s_b.
    # The rounding allowance covers the unknown unrounded SDs and means.
    mean = mean_a - mean_b
    se_bound = (sd_a + sd_b + rounding) / math.sqrt(n)
    nearest_zero = max(0.0, abs(mean) - rounding)
    result = {"n": n, "difference_of_printed_means": mean,
              "se_upper": se_bound,
              "p_t_upper": 2 * t.sf(nearest_zero / se_bound, n-1) if se_bound else 1.0}
    for coverage in (90, 95):
        radius = rounding + t.ppf((1 + coverage / 100) / 2, n-1) * se_bound
        result[f"envelope{coverage}_low"] = mean - radius
        result[f"envelope{coverage}_high"] = mean + radius
    return result


def exact_flip_p(d):
    """Two-sided sign-flip test of a symmetric null with mean statistic."""
    if len(d) > 18:
        return None  # cap explicit enumeration; do not silently substitute an approximation
    observed = abs(math.fsum(d))
    exceed = 0
    for signs in itertools.product((-1, 1), repeat=len(d)):
        value = abs(math.fsum(x * sign for x, sign in zip(d, signs)))
        exceed += value >= observed or math.isclose(value, observed, rel_tol=1e-12)
    return exceed / (2 ** len(d))


def paired_stats(d, margin):
    n = len(d)
    mean = statistics.mean(d)
    sd = statistics.stdev(d)
    se = sd / math.sqrt(n)
    result = {"n": n, "mean_difference": mean, "paired_sd": sd, "paired_se": se,
              "p_t": None, "p_sign_flip": exact_flip_p(d)}
    for coverage in (90, 95):
        radius = t.ppf((1 + coverage / 100) / 2, n-1) * se
        result[f"ci{coverage}_low"] = mean - radius if se else None
        result[f"ci{coverage}_high"] = mean + radius if se else None
    if se:
        result["p_t"] = 2 * t.sf(abs(mean) / se, n-1)
    result["equivalence_margin"] = margin
    result["p_tost"] = None
    if se and margin is not None:
        result["p_tost"] = max(t.sf((mean + margin) / se, n-1),
                               t.cdf((mean - margin) / se, n-1))
    return result


def paired_input(path):
    data = {}
    for rec in rows(path, ("seed", "model", "metric", "value")):
        key = (rec["model"], rec["metric"])
        seed = int(rec["seed"])
        by_seed = data.setdefault(key, {})
        if seed in by_seed:
            raise ValueError(f"Duplicate seed {seed} for {key}")
        by_seed[seed] = number(rec["value"])
    return data


def margins_input(path):
    margins = {}
    if path:
        for row in rows(path, ("metric", "margin")):
            metric = row["metric"]
            value = number(row["margin"])
            if metric in margins or value <= 0:
                raise ValueError(f"Duplicate or invalid margin for {metric}")
            margins[metric] = value
    return margins


def write(path, results):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, fieldnames=results[0].keys())
        table.writeheader()
        table.writerows(results)


def run(args):
    plan = main_plan(args.plan)
    if args.mode == "summary":
        summary = {}
        fields = ("model", "metric", "mean", "sample_sd", "n", "rounding_unit")
        for row in rows(args.input, fields):
            key = (row["model"], row["metric"])
            if key in summary:
                raise ValueError(f"Duplicate summary for {key}")
            summary[key] = row
    else:
        seeds = tuple(int(s) for s in args.seeds.split(","))
        if len(seeds) < 2 or len(set(seeds)) != len(seeds):
            raise ValueError("Provide at least two distinct expected seed IDs")
        data = paired_input(args.input)
        margins = margins_input(args.margins)
        if set(margins) - {m for m, _, _ in plan}:
            raise ValueError("Equivalence margins were supplied for a metric outside the plan")
    output = []
    for m, a, b in plan:
        row = {"metric": m, "treatment": a, "comparator": b}
        if args.mode == "summary":
            row.update(summary_bounds(summary[a, m], summary[b, m]))
        else:
            aa, bb = data[a, m], data[b, m]
            if set(aa) != set(seeds) or set(bb) != set(seeds):
                raise ValueError(f"Incomplete or mismatched seeds for {m}, {a}, {b}")
            row.update(paired_stats([aa[s] - bb[s] for s in seeds], margins.get(m)))
        output.append(row)
    p_fields = ["p_t_upper"] if args.mode == "summary" else ["p_t", "p_sign_flip", "p_tost"]
    for field in p_fields:
        # Uncomputable planned tests keep their place in the Holm family.
        indices = [i for i, row in enumerate(output)
                   if field != "p_tost" or row["equivalence_margin"] is not None]
        adjusted = holm([1 if output[i][field] is None else output[i][field] for i in indices])
        for row in output:
            row[field + "_holm"] = None
        for i, p in zip(indices, adjusted):
            if output[i][field] is not None:
                output[i][field + "_holm"] = p
    write(args.output, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("summary", "raw"):
        command = sub.add_parser(mode)
        command.add_argument("--input", type=Path, **(
            {"default": HERE / "published_marginals.csv"} if mode == "summary" else {"required": True}))
        command.add_argument("--plan", type=Path, default=HERE / ("comparisons_marginal.csv" if mode == "summary" else "comparisons.csv"))
        command.add_argument("--output", type=Path, required=True)
        if mode == "raw":
            command.add_argument("--seeds", default="0,1,2,3,4", help="Required complete seed panel")
            command.add_argument("--margins", type=Path, help="Optional metric,margin CSV in endpoint units")
    try:
        run(parser.parse_args())
    except (KeyError, ValueError, OSError) as e:
        parser.error(str(e))
