"""MNIST depth curves, paired endpoint estimates and the Table S9 divergence test."""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal
from io import StringIO
from math import comb, isfinite
from pathlib import Path
from statistics import mean, stdev

from astropc import divergence, mnist_depth as depth
from reproduction.experiments.run_experiments import atomic_text


METRICS = dict(online_train_ce="train_loss", online_train_acc="train_acc",
               frozen_test_ce="test_loss", frozen_test_acc="test_acc")
DELTA = {name: f"delta_{name}" + ("_pp" if name.endswith("_acc") else "") for name in METRICS}
PAIR_METRICS = [f"{model}_{name}" for model in ("pc", "astro") for name in METRICS] + list(DELTA.values())
PAIR_FIELDS = ["depth", "seed", "environment", "device", "engine", "init_sha256", "order_sha256", *PAIR_METRICS]
CURVE_FIELDS = ["depth", "seed", "model", "epoch", "updates", "train_n", "test_n", *METRICS, "order_sha256"]
RUN_FIELDS = ["depth", "seed", "model", "source", "environment", "device", "engine", "init_sha256",
              "order_sha256", "epochs", "updates", *METRICS]
OUTCOME_FIELDS = ["depth", "seed", "model", "status", "epochs_completed", "divergence_epoch", "divergence_batch",
                  "phase", "metric", "kind", "last_valid_epoch", "previous_divergences", "record"]
SUMMARY_FIELDS = ["depth", "planned_pairs", "n_pairs", "incomplete_pairs", "missing_seeds", "diverged_pc",
                  "diverged_astro", "interrupted", "pending", "environments",
                  *(f"{name}_{stat}" for name in PAIR_METRICS for stat in ("mean", "sd"))]


def write_csv(path: Path, rows: list[dict], fields=None) -> None:
    stream = StringIO()
    writer = csv.DictWriter(stream, fields or list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, stream.getvalue())


def outcomes(out: Path, selection: depth.Selection, jobs: tuple[depth.Run, ...]) -> list[dict]:
    """One row per planned run. A divergence keeps its metadata; its last valid epoch is never a result."""
    rows = []
    for job in jobs:
        row = dict.fromkeys(OUTCOME_FIELDS)
        row.update(depth=job.depth, seed=job.seed, model=job.model,
                   previous_divergences=sum(1 for _ in (out / "runs").glob(f"{job.key}-diverged-*")))
        if job in selection.curves:
            row.update(status="complete", epochs_completed=selection.curves[job].proof["epochs"])
        elif job in selection.diverged:
            record = selection.diverged[job].proof
            row.update(status="diverged", epochs_completed=record["last_valid_epoch"],
                       divergence_epoch=record["epoch"], divergence_batch=record["batch"], phase=record["phase"],
                       metric=record["metric"], kind=record["kind"], last_valid_epoch=record["last_valid_epoch"],
                       record=f"runs/{job.key}/{divergence.RECORD}")
        else:
            row["status"] = "interrupted" if job in selection.interrupted else "pending"
        rows.append(row)
    return rows


# A completed run contributes (test accuracy as a fraction, test CE).
# A recorded divergence is None. A missing key has no terminal outcome.
Endpoints = dict[depth.Run, tuple[float, float] | None]


def supplied_endpoints(path: Path) -> Endpoints:
    data = path.read_bytes()
    endpoints: Endpoints = {}
    for row in csv.DictReader(StringIO(data.decode("utf-8"))):
        job = depth.Run(int(row["depth"]), int(row["seed"]), row["model"])
        if job in endpoints:
            raise ValueError(f"Duplicate Table S9 run: {job.key}")
        if row["outcome"] == "completed":
            acc, ce = float(row["test_acc"]), float(row["test_ce"])
            if not (0 <= acc <= 1 and isfinite(ce) and ce >= 0) or row["failure_epoch"] or row["failure_batch"]:
                raise ValueError(f"Invalid Table S9 endpoint: {job.key}")
            endpoints[job] = acc, ce
        elif (row["outcome"] == "diverged" and not row["test_acc"] and not row["test_ce"]
              and 1 <= int(row["failure_epoch"]) <= depth.EPOCHS and 1 <= int(row["failure_batch"]) <= depth.BATCHES):
            endpoints[job] = None
        else:
            raise ValueError(f"Invalid Table S9 outcome: {job.key}")
    if set(endpoints) != set(depth.grid(depth.DEPTHS, depth.SEEDS, depth.MODELS)):
        raise ValueError("Incomplete Table S9 measurements.")
    return endpoints


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided conditional binomial test on the discordant seed pairs."""
    n = b + c
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2**n)


def sample_sd(values: list[float]) -> float | None:
    # Python 3.10 rounds the float variance before taking the square root.
    # Preserve the input floats exactly and round the SD once, as in the paper.
    return float(stdev(map(Decimal.from_float, values))) if len(values) > 1 else None


def estimate(row: dict, metric: str, digits: int) -> str:
    avg, sd = row[metric + "_mean"], row[metric + "_sd"]
    if avg is None:
        return "n/a"
    return f"{avg:.{digits}f}" + (f" ± {sd:.{digits}f}" if sd is not None else "")


def write_s9(out: Path, endpoints: Endpoints, jobs: tuple[depth.Run, ...]) -> None:
    """Compare divergence on paired outcomes, then accuracy and CE on paired survivors."""
    rows, test = [], None
    print("Layers  Pairs   Test accuracy (%)              Test CE (nats/example)          Diverged")
    print("                    PC       Astro-PC                  PC       Astro-PC       PC   Astro-PC")
    for d in sorted({job.depth for job in jobs}):
        seeds = {job.seed for job in jobs if job.depth == d}
        paired = {s for s in seeds if all(depth.Run(d, s, m) in endpoints for m in depth.MODELS)}
        pc, astro = ({s for s in paired if endpoints[depth.Run(d, s, m)] is None} for m in depth.MODELS)
        complete = sorted(paired - pc - astro)
        for model, failures in zip(depth.MODELS, (pc, astro)):
            values = [endpoints[depth.Run(d, s, model)] for s in complete]
            acc = [100 * value[0] for value in values if value is not None]
            ce = [value[1] for value in values if value is not None]
            rows.append(dict(depth=d, model=model, total=len(paired), diverged=len(failures),
                             complete_pairs=len(complete), accuracy_pct_mean=mean(acc) if acc else None,
                             accuracy_pct_sd=sample_sd(acc), ce_mean=mean(ce) if ce else None, ce_sd=sample_sd(ce)))
        accuracy = "  ".join(estimate(r, "accuracy_pct", 2).rjust(12) for r in rows[-2:])
        loss = "  ".join(estimate(r, "ce", 3).rjust(13) for r in rows[-2:])
        counts = "  ".join((f"{len(f)}/{len(paired)}" if paired else "n/a").rjust(7) for f in (pc, astro))
        print(f"{d:6}  {len(complete):5}   {accuracy}   {loss}   {counts}")
        if d == 8 and paired:
            test = dict(depth=d, paired_seeds=len(paired), both_completed=len(complete),
                        both_diverged=sorted(pc & astro), only_pc_diverged=sorted(pc - astro),
                        only_astro_pc_diverged=sorted(astro - pc), discordant=len(pc ^ astro),
                        exact_two_sided_p=exact_mcnemar(len(pc - astro), len(astro - pc)))
    write_csv(out / "table_s9.csv", rows)
    depth.write_json(out / "mcnemar.json", test)
    if test:
        print(f"Two-sided exact McNemar test at depth 8: {test['paired_seeds']} paired seeds, "
              f"{test['discordant']} discordant, p = {test['exact_two_sided_p']:.6g}.")
    else:
        print("McNemar test unavailable: no paired terminal outcomes at depth 8.")


def report(out: Path, selection: depth.Selection, jobs: tuple[depth.Run, ...]) -> None:
    curves = selection.curves
    if not curves and not selection.diverged:
        raise ValueError("No complete curves or recorded divergences.")
    depth.check_pairs({**curves, **selection.diverged})
    epochs, runs = [], {}
    for job, curve in curves.items():
        info = curve.proof
        key = dict(depth=job.depth, seed=job.seed, model=job.model)
        for row, order in zip(curve.rows, info["orders"], strict=True):
            epoch = int(row["epoch"])
            values = {name: float(row[column]) for name, column in METRICS.items()}
            epochs.append(dict(**key, epoch=epoch, updates=epoch * depth.BATCHES,
                               train_n=depth.TRAIN_SIZE, test_n=depth.TEST_SIZE, **values, order_sha256=order))
        runs[job] = dict(**key, source=info["source"], environment=info["environment"],
                         device=curve.config["device"], engine=info["engine"],
                         init_sha256=info["init_sha256"], order_sha256=info["order_sha256"],
                         epochs=info["epochs"], updates=info["updates"],
                         **{name: epochs[-1][name] for name in METRICS})

    status = outcomes(out, selection, jobs)
    seeds = list(dict.fromkeys(job.seed for job in jobs))
    pairs, summaries = [], []
    for d in dict.fromkeys(job.depth for job in jobs):
        complete, missing = [], []
        for seed in seeds:
            pc, astro = (runs.get(depth.Run(d, seed, model)) for model in depth.MODELS)
            if not pc or not astro:
                missing.append(seed)
                continue
            pair = {name: pc[name] for name in PAIR_FIELDS if name not in PAIR_METRICS}
            for name in METRICS:
                pair[f"pc_{name}"] = pc[name]
                pair[f"astro_{name}"] = astro[name]
                pair[DELTA[name]] = (astro[name] - pc[name]) * (100 if name.endswith("_acc") else 1)
            complete.append(pair)
        pairs.extend(complete)
        if missing:
            print(f"d={d}: excluded incomplete pairs for seeds {missing}.")
        rows = [row for row in status if row["depth"] == d]
        summary: dict = dict(depth=d, planned_pairs=len(seeds), n_pairs=len(complete), incomplete_pairs=len(missing),
                             missing_seeds=";".join(map(str, missing)),
                             **{f"diverged_{label}": sum(r["model"] == model and r["status"] == "diverged" for r in rows)
                                for label, model in zip(("pc", "astro"), depth.MODELS)},
                             interrupted=sum(r["status"] == "interrupted" for r in rows),
                             pending=sum(r["status"] == "pending" for r in rows),
                             environments=";".join(sorted({p["environment"] for p in complete})))
        for name in PAIR_METRICS:
            values = [p[name] for p in complete]
            summary[f"{name}_mean"] = mean(values) if values else None
            summary[f"{name}_sd"] = stdev(values) if len(values) > 1 else None
        summaries.append(summary)

    if len({(r["environment"], r["device"], r["engine"]) for r in runs.values()}) > 1:
        print("Environments or engines differ across pairs. Comparable protocols do not imply numerical equivalence.")
    if selection.diverged:
        print(f"Numerical divergences excluded from epoch-50 estimates without imputation: {len(selection.diverged)}.")
        for job, curve in selection.diverged.items():
            print(f"  {job.key}: {divergence.describe(curve.proof)}")
    write_csv(out / "curves.csv", epochs, CURVE_FIELDS)
    write_csv(out / "runs.csv", list(runs.values()), RUN_FIELDS)
    write_csv(out / "pairs.csv", pairs, PAIR_FIELDS)
    write_csv(out / "summary.csv", summaries, SUMMARY_FIELDS)
    write_csv(out / "outcomes.csv", status, OUTCOME_FIELDS)
    endpoints: Endpoints = {job: (r["frozen_test_acc"], r["frozen_test_ce"]) for job, r in runs.items()}
    endpoints.update(dict.fromkeys(selection.diverged))
    print("Table S9 from local runs: divergence counts use only pairs with two known outcomes.")
    write_s9(out, endpoints, jobs)
    depth.write_json(out / "depth_sources.json", dict(
        mode="local runs only", partial=len(endpoints) != 200,
        sources={job.key: curve.proof["source"] for job, curve in curves.items()},
        missing=[job.key for job in jobs if job not in endpoints]))
    print(f"{len(epochs)} epochs, {len(runs)} complete runs, {len(selection.diverged)} divergences, "
          f"{len(pairs)} pairs. Final differences: Astro-PC minus PC (accuracy in percentage points), "
          "sample standard deviation.")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--depths", type=int, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.set_defaults(report=True)
    args = parser.parse_args(argv)
    jobs = depth.grid(args.depths, args.seeds, args.models)
    with depth.study_lock(args.out):
        selection = depth.inspect(args.out, jobs, args)
        if selection.errors:
            raise ValueError("; ".join(selection.errors))
        report(args.out, selection, jobs)


if __name__ == "__main__":
    main()
