"""Paired MNIST batch timings with bitwise checks, no queue or training outputs."""

from __future__ import annotations

import argparse
from copy import deepcopy
from importlib import import_module
from itertools import islice
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch

from astropc.datasets import MD5, prepare_mnist
from . import run_experiments as queue
from .optimized_pc import TrainBatch, check_batch, check_bits
from .worker import VENDOR, verify_runtime
from .switch_protocol import install


def _setup(args, variant, device):
    base = import_module("config").Config(device=args.device, mnist_root=str(args.data))
    if args.stage == "static50":
        train = import_module("train")
        cfg = import_module("exp_static_corruptions").make_variant_config(base, args.seed, variant)
        train.set_seed(args.seed)
        loader, _ = train.make_data_loaders(cfg, device)
        model = train.build_model(cfg, device)
    else:
        stage = import_module("exp_context_switching")
        spec = stage.variant_specs(base, [variant])[0]
        cfg = stage.make_cfg(base, seed=args.seed, **spec["overrides"])
        stage.set_seed(args.seed)
        loaders, _, _, _, dim = stage.make_context_loaders(
            root=cfg.mnist_root, batch_size=cfg.batch_size, num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory, context_task="corruption", context_sequence=list(queue.CONTEXTS),
            context_scale=1, train_subset=None, test_subset=None, seed=args.seed,
            gaussian_std=.275, brightness_delta=.25, motion_kernel=11, pixel_size=5,
        )
        loader = loaders[queue.CONTEXTS[0]]
        stage.set_seed(args.seed)
        model = stage.build_context_model(cfg, device, context_dim=dim)
    cfg.validate()
    return model, cfg.make_method_cfg(log_every=200 if args.stage == "static50" else 10_000), loader


def benchmark(args, variant: str) -> dict:
    """Train two copies on the same batches; every update must agree bit for bit."""
    pc = import_module("pc")
    rng = import_module("checkpointing")._capture_rng_state
    device = torch.device(args.device)
    oracle, cfg, loader = _setup(args, variant, device)
    models = (oracle, deepcopy(oracle))
    states = [pc.initialize_pc_train_state(m, cfg) for m in models]
    steps = (pc.pc_train_batch, TrainBatch(pc))
    warmup = 12
    count = warmup + args.batches * args.repeats
    if count > len(loader):
        raise ValueError("The measured prefix including warmup must fit in the first epoch.")
    times = [[0.0] * args.repeats for _ in steps]
    pruned = 0
    for i, (x, y) in enumerate(islice(loader, count)):
        x, y = x.to(device), y.to(device)
        before = rng()
        results = {}
        for index in ((0, 1) if i % 2 == 0 else (1, 0)):
            if x.is_cuda:
                torch.cuda.synchronize()
            start = perf_counter()
            result = steps[index](models[index], x, y, cfg, states[index])
            if x.is_cuda:
                torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if i >= warmup:
                times[index][(i - warmup) // args.batches] += elapsed * 1000 / args.batches
            results[index] = result
            states[index] = result[-1]
            check_bits(before, rng(), f"RNG after batch {i + 1}")
        check_batch(oracle, results[0], models[1], results[1])
        pruned += int(sum(results[0][2].get("phago_num_newly_pruned_layers", ())))
    original, optimized = map(median, times)
    print(f"{variant}: {count} identical updates, {pruned} removals; "
          f"{original:.3f} -> {optimized:.3f} ms/batch ({original / optimized:.2f}x)", flush=True)
    return dict(variant=variant, updates=count, removals=pruned, original_ms=round(original, 3),
                optimized_ms=round(optimized, 3), speedup=round(original / optimized, 2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=queue.ROOT / "data", help="Existing torchvision MNIST root")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--stage", choices=("static50", "switch60000"), default="static50")
    parser.add_argument("--variants", nargs="+", choices=(*queue.THREE, *queue.ABLATIONS), default=queue.ABLATIONS)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--batches", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", type=Path, help="Also write the measurements to this file")
    args = parser.parse_args()
    if args.batches < 1 or args.repeats < 1 or args.seed < 0:
        parser.error("Use positive batches/repeats and a nonnegative seed.")
    raw = args.data / "MNIST" / "raw"
    if not all((raw / name).is_file() and (raw / name).with_suffix("").is_file() for name in MD5):
        parser.error("Expected the four existing MNIST archives and their raw IDX files; no download.")
    prepare_mnist(raw)
    verify_runtime()
    sys.path.insert(0, str(VENDOR))
    if args.stage == "switch60000":
        install(import_module("exp_context_switching"))
    hardware = torch.cuda.get_device_name() if args.device == "cuda" else f"CPU ({torch.get_num_threads()} threads)"
    print(f"torch {torch.__version__} | {hardware} | {args.stage} seed={args.seed} | "
          f"median of {args.repeats} x {args.batches} batches, excluding 12 warmup batches", flush=True)
    rows = [benchmark(args, variant) for variant in args.variants]
    if args.json:
        args.json.write_text(json.dumps(dict(torch=str(torch.__version__), hardware=hardware, stage=args.stage,
                                             seed=args.seed, batches=args.batches, repeats=args.repeats,
                                             variants=rows), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
