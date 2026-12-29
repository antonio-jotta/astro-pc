"""Select the constant PC step size using only disjoint MNIST validation data."""
import argparse
import math
import platform
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from protocol import ROOT, RATES, PILOT, SEEDS, MODES, digest, fit, np, ref, setup, torch, write_csv, write_json


def pilot(job):
    rate, seed = job
    try:
        ce, acc = fit(seed, rate)
        status = "ok"
    except FloatingPointError as error:
        ce = acc = None
        status = str(error)
    return dict(rate=rate, seed=seed, validation_ce=ce, validation_accuracy=acc, status=status)


def select_rate(rows):
    by_key = {(r["rate"], r["seed"]): r for r in rows}
    keys = {(rate, seed) for rate in RATES for seed in PILOT}
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Incomplete or duplicated pilot grid")
    scores = []
    for rate in RATES:
        values = [by_key[rate, s]["validation_ce"] for s in PILOT]
        valid = [v for v in values if v is not None and math.isfinite(v)]
        mean = statistics.mean(valid) if len(valid) == len(PILOT) else None
        scores.append(dict(rate=rate, valid=len(valid), mean_validation_ce=mean))
    _, best = min((s["mean_validation_ce"], s["rate"]) for s in scores if s["mean_validation_ce"] is not None)
    return best, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/MNIST/raw")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    start = time.monotonic()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    ix, val = setup(args.data, True)
    write_json(out / "protocol.json", dict(
        python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
        pc_source_commit=ref.REVISION, inputs_md5=ref.MD5, indices_sha256=digest(ix),
        validation_sha256=digest(val), subset_seed=ref.SUBSET_SEED, validation_seed=7,
        validation_per_class=150, train_per_class=200, test_size=10000, device="cpu",
        threads=1, workers=args.workers, pilot_seeds=list(PILOT), pilot_grid=RATES,
        criterion="PC mean validation CE at 96 updates; require 8 finite results; ties to lower rate",
        conditions=MODES, original_rate=0.075, seeds=list(SEEDS), epochs=3, batch_size=64,
        checkpoints=[0, 32, 64, 96], inference_steps=50))
    np.savez(out / "indices.npz", train=ix, validation=val)
    jobs = [(rate, seed) for rate in RATES for seed in PILOT]
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(args.data, True)) as pool:
        for i, row in enumerate(pool.map(pilot, jobs), 1):
            rows.append(row)
            if i % len(PILOT) == 0:
                write_csv(out / f"pilot-{row['rate']}.csv", rows[-len(PILOT):])
                print(f"{i}/{len(jobs)} pilot runs, rate {row['rate']}, {time.monotonic()-start:.1f}s", flush=True)
    write_csv(out / "pilot.csv", rows)
    best, scores = select_rate(rows)
    write_json(out / "selection.json", dict(selected_rate=best, grid=scores, seconds=time.monotonic()-start))
    print("Selected PC learning rate:", best)


if __name__ == "__main__":
    main()
