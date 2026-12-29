"""Experiment B. Drive the frozen Table 4 implementation with explicit ablations."""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
TRAINING = ROOT / "reproduction/experiments/testing/training"
sys.path.insert(0, str(TRAINING))
import run_mnist as ref

RATES = (0.075, 0.1125, 0.15, 0.225, 0.30, 0.45, 0.60, 0.90)
PILOT = range(1000, 1008)
SEEDS = range(25)
MODES = dict(A="pc", B="memory", C="full", D="pc", E="memory", F="controller", G="full")
DEVICE = torch.device("cpu")


def config(seed, mode, rate):
    if mode not in MODES.values():
        raise ValueError(mode)
    active = mode in ("controller", "full")
    cfg = ref.Config(seed=seed, device="cpu", epochs=3, num_workers=0, pc_lr_weights=rate,
                     pc_frac_memory_len=0 if mode == "pc" else 2,
                     astro_controller_enabled=active, astro_controller_leak_enabled=active,
                     astro_controller_state_coupling_enabled=active, phago_enabled=mode == "full")
    cfg.validate()
    return cfg


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj, file, indent=2, allow_nan=False)
        file.write("\n")


def digest(ix):
    return hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest()


def setup(data, tuning):
    """Load each split once per process. Calibration never loads the test set."""
    global train, evaluation
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args = argparse.Namespace(data=data, per_class=200, download=False)
    train, ix = ref.dataset(args, True)
    archived = json.loads((TRAINING / "results/protocol.json").read_text())
    if digest(ix) != archived["indices_sha256"] or ref.MD5 != archived["inputs_md5"]:
        raise ValueError("Data do not match Table 4")
    if not tuning:
        evaluation, _ = ref.dataset(args, False)
        return
    y = ref.read_idx(data, "train-labels-idx1-ubyte.gz", False)
    available = np.ones(len(y), dtype=bool)
    available[ix] = False
    rng = np.random.default_rng(7)
    val = np.concatenate([rng.choice(np.flatnonzero(available & (y == k)), 150, replace=False)
                          for k in range(10)])
    if len(np.unique(val)) != 1500 or np.intersect1d(ix, val).size:
        raise ValueError("Invalid validation sample")
    x = ref.read_idx(data, "train-images-idx3-ubyte.gz", False)
    images = torch.tensor(x[val], dtype=torch.float32).div_(255).sub_(0.1307).div_(0.3081)
    evaluation = (images.flatten(1), torch.tensor(y[val], dtype=torch.int64))
    return ix, val


def fit(seed, rate, arm=None, trace_dir=None):
    tuning = arm is None
    mode = "pc" if tuning else MODES[arm[0]]
    cfg = config(seed, mode, rate)
    torch.manual_seed(seed)
    model = ref.MLP(784, cfg.get_hidden_dims(), 10, cfg.activation_function).to(DEVICE)
    ref.attach_phagocytosis_from_cfg(model, cfg)
    pc = cfg.make_method_cfg()
    state = ref.initialize_pc_train_state(model, pc)
    generator = torch.Generator().manual_seed(seed + 100000)
    initial = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    order_hash = hashlib.sha256()
    trace = ref.ScheduleTrace(model) if mode == "full" else None
    steps, removed = 0, 0
    gains, rows = [], []
    for epoch in range(cfg.epochs + 1):
        if epoch:
            model.train()
            order = torch.randperm(len(train[1]), generator=generator)
            order_hash.update(order.numpy().tobytes())
            with torch.no_grad():
                for batch in order.split(cfg.batch_size):
                    _, _, metrics, state = ref.pc_train_batch(
                        model, train[0][batch], train[1][batch], pc, state)
                    steps += 1
                    if not math.isfinite(metrics["ce_after"]):
                        raise FloatingPointError(f"Nonfinite training CE at update {steps}")
                    if cfg.astro_controller_enabled:
                        gains.append(metrics["astro_controller_effective_gains"])
                    if trace is not None:
                        trace.append(model, metrics)
                        removed = len(trace.removals)
        if tuning:
            continue
        for split, data in [("train", train), ("test", evaluation)]:
            ce, acc = ref.evaluate(model, data, DEVICE)
            if not math.isfinite(ce):
                raise FloatingPointError(f"Nonfinite CE at {arm} seed {seed} step {steps}")
            rows.append(dict(seed=seed, arm=arm, rate=rate, updates=steps, split=split,
                             n=len(data[1]), ce=ce, accuracy=acc,
                             mean_gain=float(np.mean(gains)) if gains else 1.0, removed=removed,
                             init_sha256=initial, order_sha256=order_hash.hexdigest()))
    if steps != 96:
        raise ValueError(f"Unexpected update budget: {steps}")
    if tuning:
        ce, acc = ref.evaluate(model, evaluation, DEVICE)
        if not math.isfinite(ce):
            raise FloatingPointError("Nonfinite validation CE")
        return ce, acc
    if trace_dir and gains:
        path = trace_dir / f"{arm}-{seed:02}.npz"
        if trace is not None:
            trace.save(path)
        else:
            np.savez_compressed(path, gains=np.array(gains, dtype=np.float32))
    return rows
