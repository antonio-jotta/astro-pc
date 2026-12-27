#!/usr/bin/env python3
"""Run the pinned public static, FGSM and context-switching experiments in sequence."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = "2db791ef85a985e269cbfbf83d62fe3625ec1e48"
MD5 = {"train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
       "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
       "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
       "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c"}
MODELS = ("pc_K0", "pc_memory_K2", "astro_gain_only", "astro_gain_state_coupling",
          "astro_gain_state_coupling_leakage", "full_astro_pc", "passive_astro_pc")
CONTEXTS = "clean,gaussian_noise,motion_blur,pixelation,brightness"


def stage_data(src, target, smoke):
    """Verify canonical inputs. A smoke run writes a small *separate* IDX dataset."""
    target.mkdir(parents=True, exist_ok=True)
    for name, digest in MD5.items():
        raw = (src/name).read_bytes()
        if hashlib.md5(raw).hexdigest() != digest:
            raise ValueError("Unexpected MNIST source digest: " + name)
        decoded = gzip.decompress(raw)
        if smoke:
            n = 64 if name.startswith("train-") else 40
            dims = decoded[3]
            shape = struct.unpack_from(f">{dims}I", decoded, 4)
            size = math.prod(shape[1:])
            header = 4 + 4 * dims
            decoded = decoded[:4] + struct.pack(">I", n) + decoded[8:header + n * size]
        (target/name.removesuffix(".gz")).write_bytes(decoded)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["full", "smoke"], required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--mnist-gz", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true", help="Resume an interrupted directory with matching design")
    args = p.parse_args()
    src, out = args.upstream.resolve(), args.output.resolve()
    hashes = json.loads((HERE/"upstream_sha256.json").read_text())
    for name, expected in hashes.items():
        if hashlib.sha256((src/name).read_bytes()).hexdigest() != expected:
            p.error(f"{name} differs from the pinned public source {REF}")
    smoke = args.mode == "smoke"
    variants = ("pc_K0", "full_astro_pc", "passive_astro_pc") if smoke else MODELS
    seeds = "0,1" if smoke else "0,1,2,3,4"
    static_epochs = "1" if smoke else "50"
    common = ["--variants", ",".join(variants), "--seeds", seeds,
              "--batch_size", "64", "--num_workers", "0"]
    stages = [
        ("static", [src/"exp_static_corruptions.py", "--out_dir", "static",
                    "--epochs", static_epochs, *common]),
        ("fgsm", [src/"exp_fgsm.py", "--trained_dir", "static", "--out_dir", "fgsm",
                  "--epsilons", "0,0.01,0.02,0.03,0.04,0.05", *common]),
        ("switching", [src/"exp_context_switching.py", "--out_dir", "switching",
                       "--context_task", "corruption", "--context_sequence", CONTEXTS,
                       "--block_epochs", "1" if smoke else "2", "--cycles", "3", *common]),
        ("endpoints", [HERE.parent/"import_upstream.py",
                       "--static", "static/corrupted_mnist_raw_results.csv",
                       "--fgsm", "fgsm/fgsm_mnist_raw_results.csv",
                       "--context", "switching/context_eval_metrics.csv",
                       "--out", "seed_endpoints.csv"])]
    for plan in (("comparisons","fgsm_accuracy") if smoke else ("comparisons","adjacent","fgsm_accuracy")):
        stages.append((plan,[HERE.parent/"paired_analysis.py", "raw", "--seeds", seeds,
                             "--input", "seed_endpoints.csv", "--plan", HERE.parent/(plan+".csv"),
                             "--output", plan+".csv"]))
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    manifest = dict(source_commit=REF, mode=args.mode, seeds=seeds, variants=variants,
                    train_count=64 if smoke else 60000, test_count=40 if smoke else 10000,
                    cycles=3, static_epochs=int(static_epochs), block_epochs=1 if smoke else 2)
    if args.resume:
        if json.loads((out/"design.json").read_text()) != json.loads(json.dumps(manifest)):
            p.error("Existing run design differs from requested design")
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out/"design.json").write_text(json.dumps(manifest, indent=2))
    stage_data(args.mnist_gz, out/"data"/"MNIST"/"raw", smoke)
    for stage, command in stages:
        with (out/(stage+".log")).open("w") as log:
            print(f"Running {stage}", flush=True)
            subprocess.run([sys.executable, *command], cwd=out, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    with (out/"seed_endpoints.csv").open() as f:
        records = list(csv.DictReader(f))
    print(f"Completed {args.mode}: {len(records)} model-seed endpoints", flush=True)


if __name__ == "__main__":
    main()
