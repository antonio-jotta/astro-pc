"""Experiment B follow-up. Run the F configuration at the original rate as H.

From the repo root, use a fresh output directory for the extension.
python reproduction/experiments/step_size_control/extend_low_rate.py --base BASE --output NEW
python reproduction/experiments/step_size_control/analyze_low_rate.py --base BASE --output NEW
BASE is the completed seven-arm Experiment B directory.
"""
import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import protocol as p


def initialize(data):
    # Register H only in this worker, leaving the original seven-arm design intact.
    p.MODES["H"] = p.MODES["F"]
    p.setup(data, False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=p.ROOT / "data/MNIST/raw")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    start = time.monotonic()
    out, base = args.output, args.base
    original = json.loads((base / "protocol.json").read_text())
    reference = json.loads((p.TRAINING / "results/protocol.json").read_text())
    for key in ("inputs_md5", "indices_sha256", "epochs", "batch_size", "inference_steps"):
        if original[key] != reference[key]:
            raise ValueError(f"Different Table 4 setting: {key}")
    if (original["seeds"] != list(p.SEEDS) or original["original_rate"] != 0.075
            or original["conditions"] != p.MODES or p.MODES["F"] != "controller"
            or original["torch"] != str(p.torch.__version__) or original["numpy"] != p.np.__version__):
        raise ValueError("Check the original experiment and software versions")
    manifest = base / "source_manifest.json"
    if manifest.exists():
        for path, digest in json.loads(manifest.read_text())["sha256"].items():
            if path.startswith("reproduction/") or path.endswith("/protocol.py"):
                if hashlib.sha256((p.ROOT / path).read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Changed training source: {path}")
    rate = original["original_rate"]
    cfg = p.config(0, p.MODES["F"], rate)
    if cfg.phago_enabled or not cfg.astro_controller_enabled or cfg.pc_frac_memory_len != 2:
        raise ValueError("Expected K=2 with active controller and no pruning")
    out.mkdir(parents=True, exist_ok=False)
    (out / "runs").mkdir()
    (out / "traces").mkdir()
    p.write_json(out / "protocol_H.json", dict(
        arm="H", mode=p.MODES["F"], rate=rate, seeds=list(p.SEEDS), workers=args.workers,
        controller=True, coupling=cfg.astro_controller_state_coupling_enabled,
        leakage=cfg.astro_controller_leak_enabled, pruning=cfg.phago_enabled,
        memory=cfg.pc_frac_memory_len, torch=original["torch"], numpy=original["numpy"],
        inputs_md5=original["inputs_md5"], indices_sha256=original["indices_sha256"],
        checkpoints=original["checkpoints"], base=base.name,
        base_metrics_sha256=hashlib.sha256((base / "metrics.csv").read_bytes()).hexdigest()))
    records = []
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.data,)) as pool:
        jobs = {pool.submit(p.fit, s, rate, "H", out / "traces"): s for s in p.SEEDS}
        for i, future in enumerate(as_completed(jobs), 1):
            seed = jobs[future]
            rows = future.result()
            p.write_csv(out / "runs" / f"H-{seed:02}.csv", rows)
            records.extend(rows)
            print(f"{i}/{len(jobs)} H seed {seed:02} after {time.monotonic()-start:.1f}s", flush=True)
    records.sort(key=lambda r: (r["seed"], r["updates"], r["split"] == "test"))
    p.write_csv(out / "metrics_H.csv", records)
    p.write_json(out / "run_H.json", dict(seconds=time.monotonic()-start, fits=len(jobs),
                                          measurements=len(records)))


if __name__ == "__main__":
    main()
