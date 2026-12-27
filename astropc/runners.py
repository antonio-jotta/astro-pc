"""Argument adapters. The scientific runners keep their own imports and RNG."""

import argparse
import json
import os
from pathlib import Path
import shutil

from reproduction.experiments import run_experiments as queue
from reproduction.experiments.records import read_record

from .experiments import from_queue
from .plans import Plan
from .registry import RAW, TESTING, VENDOR


def clean_weights(base: Path, target: Path | None = None, seeds=range(5)) -> list[Path]:
    """Expose selected matched one-epoch pairs to the original flat-directory readers."""
    paths = []
    for seed in seeds:
        attempt = base / "clean60000" / f"seed-{seed}"
        if not attempt.exists():
            accepted = from_queue(base, "clean60000", seed, queue.PAIR)
            if accepted:
                attempt = accepted
        data = attempt / "data"
        protocol = data / "protocol.json"
        paths.append(protocol)
        if protocol.is_file():
            queue.results("clean60000", seed, attempt)
            queue.Training("clean60000", seed, queue.PAIR, attempt).verify()
        for model in ("PC", "Astro-PC"):
            weight = data / "weights" / f"{model}-seed{seed}.pt"
            paths.append(weight)
            if target:
                shutil.copyfile(weight, target / weight.name)
    return paths


def companion(plan: Plan, args: argparse.Namespace) -> None:
    name, out = plan.experiment.name, plan.out
    components = TESTING / "components"
    mnist = TESTING / "mnist"
    training = TESTING / "training"
    replay = training / "replay"
    replicate = TESTING / "statistics" / "replicate"
    workers = ["--workers", str(args.workers)] if args.workers is not None else []
    if name in ("xor", "xor-smoothing"):
        smoothing = name == "xor-smoothing"
        marker = out / ("batch_gain_mean_rolling.pdf" if smoothing else "xor_train_test_accuracy.pdf")
        if not args.report:
            if smoothing:
                plan.module("astropc.analysis.xor", out)
            else:
                status = out / "xor_seed0/status.json"
                if not status.exists() or read_record(status)["status"] != "completed":
                    plan.command(mnist / "rerun_xor.py", "--astro-repo", VENDOR, "--out", out)
        plan.notes.append("Train seed 0, test seed 1. Plot the recorded numerical stream after training.")
        plan.module("astropc.analysis.paper", name, "--input", args.input or out, "--out", out)
    elif name == "xor-calibration":
        plan.require(components / "probe.py")
        for stage in ("calibration_unscaled", "calibration"):
            folder = out / stage
            plan.record(stage, (folder / "protocol.json").is_file(), folder.exists())
            if not args.report:
                if folder.exists():
                    plan.blockers.append(f"{folder}: calibration cannot resume. Choose another --output directory.")
                plan.command(components / "learning_sweep.py", "--out", folder, "--stage", stage, *workers)
        return
    elif name == "xor-sweep":
        plan.require(*(components / script for script in ("learning_sweep.py", "probe.py", "analyze_sweep.py", "analyze.py")))
        protocol = out / "protocol.json"
        metrics = out / "seed_metrics.csv"
        analyze = args.report or metrics.is_file()
        plan.notes.append(f"{len(plan.seeds)} seeds × 6 budgets × 7 variants = {len(plan.seeds) * 42} fits.")
        if analyze:
            plan.require(metrics, protocol, out / "gradient_drift.csv.gz", out / "mismatch_ticks.csv.gz")
            if protocol.is_file() and read_record(protocol).get("seeds") != list(plan.seeds):
                plan.blockers.append("XOR seeds differ. Specify the original --seeds or choose another --output.")
            plan.notes.append("Existing measurements: validate and rebuild analysis only.")
        elif queue.has_outputs(out):
            plan.blockers.append("Incomplete XOR sweep. Choose a fresh --output directory.")
        plan.module("reproduction.experiments.xor_sweep", "--components", components, "--out", out,
                    "--seeds", *plan.seeds, *workers, *(["--report-only"] if analyze else []))
        plan.record(name, (out / "table_s5.csv").is_file() and not plan.blockers, out.exists())
        return
    elif name == "xor-distractors":
        marker = out / "contrasts.csv"
        plan.require(components / "probe.py", components / "analyze.py")
        if args.report or (out / "seed_metrics.csv").exists():
            plan.require(out / "seed_metrics.csv", out / "protocol.json")
            if not args.report:
                plan.notes.append("Existing measurements: validate and rebuild analysis only.")
        else:
            plan.command(components / "probe.py", "--out", out, *workers)
        plan.command(components / "analyze.py", out)
    elif name in ("mnist-replay", "replay-traces", "replay-fgsm"):
        analysis = out / "analysis"
        if name == "mnist-replay":
            marker = analysis / "endpoint_contrasts.csv"
            if args.report:
                plan.command(replay / "analysis.py", out)
            else:
                plan.require(*(replay / f"{s}.py" for s in ("analysis", "replay_mnist", "replay_core",
                                                            "describe_traces", "fgsm_replay", "mismatch_stats")))
                if plan.seeds == tuple(range(5)):
                    plan.command(replay / "run_all.py", "--data", RAW, "--out", out, *workers)
                else:
                    plan.module("reproduction.experiments.controls", "replay", "--seeds", *plan.seeds,
                                "--data", RAW, "--out", out, *workers)
        elif name == "replay-traces":
            marker = analysis / "mismatch_spread.csv"
            plan.command(replay / "describe_traces.py", out)
            plan.command(replay / "mismatch_stats.py", out)
        else:
            marker = analysis / "fgsm_summary.csv"
            plan.command(replay / "fgsm_replay.py", out)
        if name != "mnist-replay" or args.report:
            if not (out / "short").is_dir() or not (out / "full").is_dir():
                plan.blockers.append(f"Missing short/ or full/ results from mnist-replay in {out}.")
    elif name in ("curvature", "confidence", "pruning-control"):
        weights = args.input
        methods = ("Astro-PC",) if name == "pruning-control" else ("PC", "Astro-PC")
        if weights is None:
            weights = out.parent / "clean60000"
            if "clean60000" not in plan.predecessors:
                plan.require(*clean_weights(out.parent, seeds=plan.seeds))
            plan.notes.append("Input: clean60000 masked weights (seeds 0–4) or --input DIR.")
        else:
            plan.require(*(weights / f"{model}-seed{seed}.pt" for model in methods for seed in plan.seeds))
        if name == "curvature":
            marker = out / "mnist_curvature.csv"
            if args.input and len(list(weights.glob("*.pt"))) != 2 * len(plan.seeds):
                plan.blockers.append("Curvature requires one pair of weights per selected seed.")
            plan.command(training / "measure_curvature.py", "--data", RAW, "--checkpoints", weights, "--output", marker)
        else:
            confidence = name == "confidence"
            marker = out / ("summary.csv" if confidence else "contrasts.csv")
            flags = ["--upstream", str(VENDOR)] if confidence else workers
            if not confidence and os.name == "nt":
                plan.blockers.append("pruning_control.py requires fork. Run it on Linux or WSL.")
            module = "confidence_readouts" if confidence else "pruning_control"
            options = ("--weights", weights, "--mnist-gz", RAW, "--out", out, *flags)
            if plan.seeds == tuple(range(5)):
                plan.command(replicate / (module + ".py"), *options)
            else:
                plan.module("reproduction.experiments.controls", module, "--seeds", *plan.seeds, *options)
    else:
        raise ValueError(f"No external adapter for {name}")
    plan.record(name, marker.is_file(), out.exists())
    if not args.report and name in ("mnist-replay", "confidence", "pruning-control") and out.exists():
        plan.blockers.append(f"{name} requires a new directory. Choose a different --output path.")


def record_protocol(plan: Plan):
    """Distinguish a control subset from its full reference panel."""
    name = plan.experiment.name
    seeds = list(plan.seeds or range(12))
    result = dict(section=name, mode="local runs only", seeds=seeds,
                  partial=bool(plan.experiment.selectable and set(seeds) != set(plan.experiment.selectable)))
    if name == "mnist-replay":
        result["donors"] = [s + 1000 for s in seeds]
    if name in ("xor-sweep", "xor-distractors"):
        result["protocol"] = read_record(plan.out / "protocol.json")
    queue.atomic_text(plan.out / "reconstruction.json", json.dumps(result, indent=2) + "\n")
    if result["partial"]:
        print(f"PARTIAL: {name}, seeds {seeds}.")
