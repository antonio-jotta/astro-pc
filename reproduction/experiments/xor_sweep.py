"""Run and analyze matched XOR trials across inference budgets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from importlib import import_module
from itertools import product
import json
from pathlib import Path
import platform
import sys

from astropc.analysis import paper
from .records import read_record, require
from .run_experiments import has_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    seeds, out = args.seeds, args.out
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or min(seeds) < 0 or set(seeds) & {10000, 10001, 10002}:
        parser.error("Use at least two distinct nonnegative analysis seeds, disjoint from calibration.")

    # The pinned companion imports probe by its flat module name.
    sys.path.insert(0, str(args.components))
    sweep = import_module("learning_sweep")
    cfg = replace(sweep.SETTINGS, epochs=160)
    design = dict(stage="analysis", config=dict(asdict(cfg), widths=list(cfg.widths)), seeds=seeds,
                  budgets=list(sweep.BUDGETS), variants=list(sweep.VARIANTS),
                  initial_second_coordinate_scale=0.1, threshold=sweep.THRESHOLD,
                  cap=cfg.epochs * cfg.train_size // cfg.batch_size)
    protocol = out / "protocol.json"
    if args.report_only:
        require(read_record(protocol), **design)
    else:
        out.mkdir(parents=True, exist_ok=True)
        if has_outputs(out):
            parser.error("Choose an empty output directory for a new sweep.")
        jobs = [(s, n, v, cfg, "analysis") for s, n, v in product(sorted(seeds), sweep.BUDGETS, sweep.VARIANTS)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(sweep.run, jobs))
        sweep.save_csv(out / "seed_metrics.csv", [result[0] for result in results])
        for index, name in enumerate(("epochs", "gradient_drift", "mismatch_ticks"), 1):
            sweep.export(out / f"{name}.csv.gz", [row for result in results for row in result[index]])
        info = dict(design, python=platform.python_version(), numpy=sweep.np.__version__)
        protocol.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {len(results)} runs to {out}", flush=True)

    paper.run(args.components / "analyze_sweep.py", out)
    paper.xor_sweep_tables(out, out, set(seeds))


if __name__ == "__main__":
    main()
