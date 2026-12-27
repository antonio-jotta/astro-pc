"""Queue integration and individual, per-seed invocations of its original runners."""

import argparse
from collections import Counter
from pathlib import Path

from reproduction.experiments import run_experiments as queue
from reproduction.experiments.records import (check_clean, check_design, read_record, reference_config,
                                           resume_epoch, training_inputs, verify_inputs)

from .plans import Plan
from .registry import CONTROLS, QUEUES, STAGES, TESTING


def describe_reference(plan: Plan) -> None:
    name = plan.experiment.name
    if name in (*CONTROLS, "mnist-replay"):
        plan.notes.append("Scientific reference implementation: companion + vendor 2db791e, drift logging=off.")
        if name == "mnist-replay":
            plan.notes.append("Live/donor: K=2 coupling=0.5; replay uses recorded interventions; "
                              "self_no_memory K=0, other arms K=2; full FGSM epsilon=0.05.")
        else:
            plan.notes.append("M02 weights: PC K=0 coupling=off, Astro K=2 coupling=0.5. "
                              "Only pruning-control refits Astro (pruning off).")
        return
    stages = STAGES.get(name, ())
    if name in QUEUES:
        stages = tuple(dict.fromkeys(s for s, _, _ in queue.plan([0], name == "mnist-ablations")))
    if not stages:
        return
    plan.notes.extend((
        "Scientific reference implementation: training/vendor 2db791e; drift logging=off.",
        "MNIST: 256/256/256/128 tanh, float32, batch=64, steps=50, state_lr=0.025, "
        "beta=3, lr_weights=0.075, rho=0.85 normalized, period=100, smoothing=gain_scale=0.25.",
    ))
    for stage in stages:
        models = plan.models or queue.models_for(stage, None)
        settings = []
        for model in models:
            cfg = reference_config(model, stage)
            strength = (cfg["astro_controller_state_coupling_strength"]
                        if cfg["astro_controller_state_coupling_enabled"] else "off")
            settings.append(f"{model}: K={cfg['pc_frac_memory_len']} coupling={strength}")
        budget = {"clean2000": "3 epochs", "clean60000": "1 epoch, epsilon=0.05",
                  "fgsm50": "epsilon=0,0.01,0.02,0.03,0.04,0.05", "frozen50": "epoch 50",
                  "static50": "50 epochs",
                  "switch512": "15 blocks x 2 epochs, 512/1000",
                  "switch60000": "15 blocks x 2 epochs"}[stage]
        label = stage
        plan.notes.append(f"{label} ({budget}): " + "; ".join(settings))


def plan_queue(plan: Plan, args: argparse.Namespace) -> None:
    ablations = plan.experiment.name == "mnist-ablations"
    base = plan.out
    if ablations:
        if (args.output or args.report) and base.name == "ablations":
            base = base.parent
        plan.out = base / "ablations"
    variants = plan.models if ablations else None
    stages = Counter()
    trained = {}
    reuse = None if args.report else args.input
    if reuse is None and not args.report:
        if (any((base / stage).is_dir() for stage in queue.TITLES)
                or ablations and any((base / variant).is_dir() for variant in plan.models)):
            reuse = base
    if reuse and not reuse.is_dir():
        plan.blockers.append(f"Missing standalone task directory: {reuse}")
    for job in queue.plan(plan.seeds, ablations, variants):
        key = queue.key(*job)
        stages[job[0]] += 1
        try:
            accepted = queue.accepted_attempt(plan.out, key)
            stage, seed, variant = job
            if accepted is None and reuse:
                accepted = queue.standalone_source(reuse, stage, seed, variant, trained.get((seed, variant)))
                if accepted:
                    plan.notes.append(f"{key}: import from {accepted} without retraining")
            if stage == "static50" and accepted:
                trained[seed, variant] = accepted
            if stage in ("fgsm50", "frozen50") and not accepted and (seed, variant) in trained:
                queue.Training("static50", seed, queue.models_for(stage, variant), trained[seed, variant]).verify()
        except (ValueError, KeyError, TypeError, OSError) as exc:
            plan.blockers.append(f"Invalid receipt for {key}: {exc}")
            accepted = None
        folder = plan.out / "tasks" / key
        plan.record(key, accepted is not None, folder.exists() or (plan.out / "archives" / f"{key}.zip").exists())
    plan.notes.append("; ".join(f"{name}: {count}" for name, count in stages.items()))
    plan.notes.append("fgsm50" + ("" if ablations else " and frozen50") +
                      " ← accepted static50 run for the same seed and variant. The queue resumes automatically.")
    if ablations:
        plan.notes.append("Intermediate variants. For the comparators, run mnist-static, "
                          "mnist-fgsm and mnist-switching with the same seeds.")
    flags = ["--ablations"] if ablations else []
    if reuse:
        flags.extend(("--input", str(reuse)))
    if args.original:
        flags.append("--original")
    if args.variants:
        flags.extend(("--variants", *plan.models))
    if args.check:
        flags.append("--check")
    plan.command(Path(queue.__file__), *flags, "--out", base, "--seeds", *plan.seeds)


def check_training(plan: Plan, static: Path, seed: int) -> None:
    try:
        plan.require(static / "corrupted_mnist_raw_results.csv")
        verify_inputs(static, training_inputs(static, seed, plan.models))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        plan.blockers.append(f"Incompatible static50 checkpoint configuration: {static}: {exc}")


def check_interrupted(stage: str, seed: int, data: Path, models: tuple[str, ...], args: argparse.Namespace) -> None:
    if stage == "switch60000":
        raise ValueError("Switching: missing sampler RNG state. Restart in a new --output directory.")
    if stage == "static50":
        if (data.parent / "training.json").exists():
            raise ValueError(f"Completed static50 run has changed: {data}. Choose another output directory.")
        workers = args.workers if args.workers is not None else 2
        runs = data / "runs"
        expected = {f"{model}__seed{seed}": model for model in models}
        if runs.exists():
            for run in runs.iterdir():
                if run.name not in expected or run.is_symlink():
                    raise ValueError(f"Unexpected static50 run: {run}")
                if resume_epoch(run, seed, expected[run.name], workers) == 50:
                    queue.static_epochs(run, seed)
        check_design(data / "manifest.json", stage, seed, models)
        if not args.resume:
            raise ValueError("Interrupted static50: use --resume to check state and RNG or choose a new --output.")
    elif stage == "switch512" and not (data / f"context_seed_{seed}.csv").exists():
        check_design(data / "protocol.json", stage, seed, models)
    elif stage == "fgsm50" and not (data.parent / "evaluation.json").exists():
        check_design(data / "manifest.json", stage, seed, models)
    else:
        raise ValueError(f"{data}: incomplete or incompatible run. Choose another output directory.")


def from_queue(base: Path, stage: str, seed: int, models: tuple[str, ...]) -> Path | None:
    if models == queue.models_for(stage, None):
        return queue.accepted_attempt(base, queue.key(stage, seed))
    if len(models) == 1 and models[0] in queue.ABLATIONS and stage in ("static50", "fgsm50", "switch60000"):
        root = base if base.name == "ablations" else base / "ablations"
        return queue.accepted_attempt(root, queue.key(stage, seed, models[0]))
    return None


def standalone(plan: Plan, args: argparse.Namespace) -> None:
    plan.notes.append("One task per protocol and seed under <output>/<protocol>/seed-N.")
    passive = plan.experiment.name == "mnist-passive"
    stages = STAGES[plan.experiment.name]
    for seed in plan.seeds:
        for stage in stages:
            attempt = plan.out / stage / f"seed-{seed}"
            key = queue.key(stage, seed)
            try:
                evaluation_stage = stage in ("fgsm50", "frozen50")
                static = plan.out / "static50" / f"seed-{seed}" / "data"
                using_queue = False
                if evaluation_stage and args.input:
                    direct = args.input / "static50" / f"seed-{seed}" / "data"
                    if direct.is_dir() and plan.models == queue.models_for("static50", None):
                        static = direct
                    elif (args.input / "tasks").is_dir() or (args.input / "ablations").is_dir():
                        accepted = from_queue(args.input, "static50", seed, plan.models)
                        if accepted is None:
                            raise ValueError(f"Missing accepted static50 for {key} in {args.input}")
                        static = accepted / "data"
                        using_queue = True
                    else:
                        static = direct if (args.input / "static50").is_dir() else args.input
                elif evaluation_stage and not static.exists():
                    accepted = from_queue(plan.out, "static50", seed, plan.models)
                    if accepted:
                        static = accepted / "data"
                        using_queue = True
                if (not attempt.exists() and not args.device and not passive and
                        (using_queue or not evaluation_stage)):
                    accepted = from_queue(args.input or plan.out, stage, seed, plan.models)
                    if accepted is not None:
                        if stage in ("clean60000", "static50") and not args.report:
                            queue.Training(stage, seed, plan.models, accepted).verify()
                        plan.record(key, True, True)
                        plan.notes.append(f"{key}: accepted queue measurement from {accepted}")
                        continue
                    if args.input and not evaluation_stage:
                        raise ValueError(f"Missing accepted task {key} in {args.input}")
                data = attempt / "data"
                evaluation = (queue.Evaluation(stage, seed, plan.models, static, attempt)
                              if evaluation_stage else None)
                training = (queue.Training(stage, seed, plan.models, attempt)
                            if stage in ("static50", "clean60000") else None)
                done = False
                if attempt.exists():
                    if stage == "fgsm50":
                        design = read_record(data / "manifest.json")
                        if Path(design["trained_dir"]).resolve() != static.resolve():
                            raise ValueError(f"{data}: different training source. Choose a new --output directory.")
                    if stage.startswith("clean") and (data / "protocol.json").is_file():
                        check_clean(data / "protocol.json", stage, seed, args.device or "cpu")
                    try:
                        files = queue.results(stage, seed, attempt, models=plan.models, device=args.device or "cpu")
                        done = True
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        plan.notes.append(f"{key}: {exc}")
                        if args.report:
                            raise
                        check_interrupted(stage, seed, data, plan.models, args)
                    if done and training is not None and not args.report:
                        training.verify()
                    if done and evaluation is not None:
                        evaluation.verify()
            except (OSError, ValueError, KeyError, TypeError) as exc:
                plan.blockers.append(f"{key}: {exc}")
                plan.record(key, False, True)
                continue
            plan.record(key, done, attempt.exists())
            if done or args.report:
                continue
            if evaluation is not None:
                if "mnist-static" not in plan.predecessors and not passive:
                    check_training(plan, static, seed)
                plan.evaluations[len(plan.commands)] = evaluation
            if training is not None:
                plan.trainings[len(plan.commands)] = training
            command = queue.command(stage, seed, TESTING, attempt, static, models=plan.models,
                                    optimized=not args.original)
            if command[0] == queue.WORKER:
                plan.require(command[1])
            for flag, value in (("--device", args.device), ("--num_workers", args.workers)):
                if value is not None and flag in command:
                    command[command.index(flag) + 1] = value
            plan.command(command[0], *command[1:])
