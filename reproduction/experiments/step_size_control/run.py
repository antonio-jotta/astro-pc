"""Run the seven paired Table 4 conditions after tune.py freezes the PC rate."""
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from protocol import ROOT, MODES, SEEDS, fit, setup, write_csv, write_json
from tune import select_rate


def selected_rate(out):
    selection = json.loads((out / "selection.json").read_text())
    with (out / "pilot.csv").open(newline="") as file:
        rows = [dict(rate=float(r["rate"]), seed=int(r["seed"]),
                     validation_ce=float(r["validation_ce"]) if r["validation_ce"] else None)
                for r in csv.DictReader(file)]
    best, scores = select_rate(rows)
    if selection["selected_rate"] != best or selection["grid"] != scores:
        raise ValueError("Frozen rate does not match the validation results")
    return best


def check_local(rows, path):
    arms = {"PC": "A", "Astro-PC": "C"}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reference = {(arms[r["model"]], int(r["updates"]), r["split"]):
                     (int(r["n"]), float(r["ce"]), float(r["accuracy"]))
                     for r in csv.DictReader(file) if int(r["seed"]) == 0}
    actual = {(r["arm"], r["updates"], r["split"]): (r["n"], r["ce"], r["accuracy"]) for r in rows}
    if len(actual) != 16 or actual != reference:
        raise ValueError(f"Local reference mismatch: {set(actual.items()) ^ set(reference.items())}")
    return dict(seed=0, identical_records=len(actual), fields=["n", "ce", "accuracy"])


def check_pairs(records):
    paired = {}
    for row in records:
        key = row["seed"], row["updates"]
        identity = row["init_sha256"], row["order_sha256"]
        if paired.setdefault(key, identity) != identity:
            raise ValueError(f"Unpaired initialization or minibatches at {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/MNIST/raw")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--local-reference", type=Path, help="Local run_mnist.py seed 0 metrics.csv")
    args = parser.parse_args()
    start = time.monotonic()
    out = args.output
    best = selected_rate(out)
    rates = {arm: 0.075 if arm in "ABC" else best for arm in MODES}
    print("Frozen design:", rates, flush=True)
    (out / "runs").mkdir()
    traces = out / "traces"
    traces.mkdir()
    records = []
    jobs = [(s, a) for s in SEEDS for a in rates]

    def collect(futures):
        for future in as_completed(futures):
            seed, arm = futures[future]
            rows = future.result()
            write_csv(out / "runs" / f"{arm}-{seed:02}.csv", rows)
            records.extend(rows)
            print(f"{len(records)//8}/{len(jobs)} seed {seed:02} {arm} after "
                  f"{time.monotonic()-start:.1f}s", flush=True)

    with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(args.data, False)) as pool:
        if args.local_reference:
            checks = [(0, "A"), (0, "C")]
            collect({pool.submit(fit, s, rates[a], a, traces): (s, a) for s, a in checks})
            write_json(out / "local_check.json", check_local(records, args.local_reference))
            print("Local reference matched exactly for seed 0", flush=True)
        else:
            checks = []
        collect({pool.submit(fit, s, rates[a], a, traces): (s, a) for s, a in jobs if (s, a) not in checks})
    check_pairs(records)
    records.sort(key=lambda r: (r["seed"], r["arm"], r["updates"], r["split"] == "test"))
    write_csv(out / "metrics.csv", records)
    write_json(out / "run.json", dict(seconds=time.monotonic()-start, workers=args.workers, rates=rates,
                                      fits=len(jobs), checkpoints=len(records), pairing_verified=True))


if __name__ == "__main__":
    main()
