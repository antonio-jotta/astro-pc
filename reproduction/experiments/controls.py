"""Run a subset of the pinned five-seed controls in an isolated interpreter."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from importlib import import_module
from pathlib import Path
import runpy
from statistics import fmean
import sys

TESTING = Path(__file__).parent / "testing"
REPLAY = TESTING / "training/replay"


def replay_tables(folder, seeds):
    sys.path.insert(0, str(REPLAY))
    import analysis

    analysis.SEEDS = seeds
    sys.argv = ["analysis.py", str(folder)]
    analysis.main()
    for name in ("describe_traces", "mismatch_stats", "fgsm_replay"):
        runpy.run_path(str(REPLAY / (name + ".py")), run_name="__main__")
    # The five-seed FGSM script divides both sums by a literal five.
    dest = folder / "analysis"
    with (dest / "fgsm_differences.csv").open(newline="") as stream:
        values = list(csv.DictReader(stream))
    path = dest / "fgsm_summary.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        pairs = [r for r in values if (r["arm"], r["metric"]) == (row["comparator"], row["metric"])]
        if len(pairs) != len(seeds):
            raise ValueError("Incomplete replay FGSM contrast")
        for field in ("live", "comparator"):
            row[field + "_mean"] = fmean(float(r[field]) for r in pairs)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def replay(args):
    sys.path.insert(0, str(REPLAY))
    from run_all import execute

    if args.data:
        args.out.mkdir(parents=True, exist_ok=False)
        arms = ("self_replay", "donor_replay", "donor_gains_own_mask", "mean_gain_own_mask", "self_no_memory")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for budget in ("short", "full"):
                base = ["--data", str(args.data), "--out", str(args.out), "--budget", budget]
                live = [(a, s + offset) for s in args.seeds for a, offset in (("full_live", 0), ("donor_live", 1000))]
                for phase in (live, [(a, s) for s in args.seeds for a in arms]):
                    list(pool.map(execute, [base + ["--arm", a, "--seed", str(s)] for a, s in phase]))
    replay_tables(args.out, args.seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", choices=("confidence_readouts", "pruning_control", "replay"))
    parser.add_argument("--seeds", nargs="+", required=True, type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args, flags = parser.parse_known_args()
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2 or not set(args.seeds) <= set(range(5)):
        parser.error("Choose at least two distinct recipient seeds in 0–4.")
    if args.control == "replay":
        if flags:
            parser.error(f"Unexpected replay options: {flags}")
        replay(args)
        return
    sys.path.insert(0, str(TESTING / "statistics/replicate"))
    module = import_module(args.control)
    # In these two pinned modules every range(5) enumerates the same seed panel.
    # This override is local to the script. It never changes Python's builtins.
    module.range = lambda *a: args.seeds if a == (5,) else range(*a)
    sys.argv = [args.control, *flags, "--out", str(args.out)]
    if args.control == "pruning_control":
        sys.argv.extend(("--workers", str(args.workers)))
    module.main()


if __name__ == "__main__":
    main()
