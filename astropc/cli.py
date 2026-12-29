"""Run Astro-PC experiments, inspect protocols and rebuild paper results."""

import argparse
from contextlib import ExitStack
import csv
from dataclasses import replace
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import divergence, experiments, runners
from .datasets import prepare_mnist
from .plans import Plan
from .registry import (COMPANION, CONTROLS, MEASUREMENT_REPORTS, MNIST_DEPTHS, OUTPUT,
                       QUEUES, RAW, REGISTRY, REPORT, ROOT, STAGES, TESTING, Experiment)


def parse_seeds(values: list[str] | str) -> list[int]:
    """Expand inclusive ranges in input order; never sort or silently deduplicate."""
    tokens = [values] if isinstance(values, str) else values
    if any(not token.strip() for token in tokens):
        raise ValueError("Missing seed.")
    seeds: list[int] = []
    seen: set[int] = set()
    for part in " ".join(tokens).split(","):
        if not part.strip():
            raise ValueError("Missing seed. Use a list such as --seeds 0-2,5,8-10.")
        for item in part.split():
            if not re.fullmatch(r"[0-9]+(?:-[0-9]+)?", item):
                raise ValueError(f"Invalid seed {item!r}. Use nonnegative integers or ranges such as 5-8.")
            start, _, end = item.partition("-")
            first, last = int(start), int(end or start)
            if last < first:
                raise ValueError(f"Seed range must be in ascending order: {item}")
            for seed in range(first, last + 1):
                if seed in seen:
                    raise ValueError(f"Duplicate seed: {seed}")
                seen.add(seed)
                seeds.append(seed)
    return seeds


def selection(exp: Experiment, args: argparse.Namespace) -> Plan:
    seeds, models = exp.selectable, exp.defaults
    if args.seeds:
        if not seeds:
            raise ValueError(f"{exp.name} does not accept a seed override ({exp.seeds}).")
        seeds = tuple(parse_seeds(args.seeds))
        if exp.name == "xor" and seeds != (0,):
            raise ValueError("The diagnostic uses training seed 0 and test seed 1.")
        if exp.name in ("xor-sweep", "mnist-replay", "confidence", "pruning-control") and len(seeds) < 2:
            raise ValueError(f"{exp.name} requires at least two seeds.")
        if exp.name == "xor-sweep" and set(seeds).intersection(range(10000, 10003)):
            raise ValueError("Seeds 10000–10002 are reserved for XOR calibration.")
        if not set(seeds) <= set(exp.selectable):
            raise ValueError(f"Choose seeds from {exp.seeds} for {exp.name}.")
    if args.variants:
        if not exp.variants:
            raise ValueError(f"{exp.name} has a fixed model panel and does not accept --variants.")
        requested = [v.strip() for item in args.variants for v in item.split(",")]
        if requested == ["all"]:
            requested = list(exp.variants)
        for model in requested:
            if model not in exp.variants:
                raise ValueError(f"Invalid variant {model!r} for {exp.name}. Choose from {', '.join(exp.variants)}.")
            if requested.count(model) > 1:
                raise ValueError(f"Duplicate variant: {model}")
        models = tuple(requested)
        if exp.name == "mnist-ablations":
            models = tuple(m for m in exp.variants if m in models)
    name = exp.name
    supplied = args.report and name == "mnist-ablations" and not args.input
    if supplied and (args.seeds or args.variants):
        raise ValueError("Table 12 uses a fixed set of 25 seeds. Use --input QUEUE for your own results.")
    if name == "paper" and args.report:
        default = args.input / "report" if args.input else REPORT
    elif args.measurements or name == "mnist-step-size" and args.report and not args.input:
        default = REPORT / "sections" / name
    elif args.report and args.input:
        default = args.input / "report" / name
    elif name in QUEUES:
        default = OUTPUT
    elif name == "mnist-passive":
        default = OUTPUT / name
    elif name in STAGES or exp.members:
        default = OUTPUT
    elif name in ("replay-fgsm", "replay-traces"):
        default = OUTPUT / "mnist-replay"
    else:
        default = OUTPUT / name
    out = args.output or args.out or default
    if name == "mnist-passive" and out.name != name and not (args.report and args.input):
        out = out / name
    if out.resolve().is_relative_to(ROOT / "reproduction"):
        raise ValueError("Choose an output directory outside the reference sources.")
    custom = (seeds != exp.selectable or models != exp.defaults or args.device is not None
              or args.workers is not None)
    plan = Plan(exp, out, seeds, models, custom)
    if args.device:
        plan.notes.append(f"Requested device: {args.device}")
    if args.workers is not None:
        plan.notes.append(f"Workers: {args.workers}")
    if name in (*QUEUES, *STAGES) and not args.report:
        plan.notes.append("Active state coupling is 0.5 with either implementation. --original only changes the engine.")
        if name in ("mnist-switching", "mnist-switching-small", *QUEUES):
            plan.notes.append("Switching: clean,gaussian_noise,motion_blur,pixelation,brightness × 3. "
                              "Two epochs per block, five evaluations per block, active coupling 0.5.")
        if args.original or name == "frozen50":
            plan.notes.append("Execution: original scripts from 2db791e.")
        else:
            plan.require(experiments.queue.WORKER, experiments.queue.EXPERIMENTS_DIR / "optimized_pc.py",
                         TESTING / "statistics/replicate/upstream_sha256.json")
            plan.notes.append("Execution: the launcher selects the optimized implementation at startup "
                              "if the validation receipt matches this environment. Otherwise it runs the original scripts. "
                              "Check with python -m astropc validate --status or use --original for the reference.")
    return plan


def validate_options(name: str, args: argparse.Namespace) -> None:
    if args.depths and name != "depth":
        raise ValueError("--depths applies only to depth (MNIST).")
    if args.repeat_diverged and (name != "depth" or args.report):
        raise ValueError("--repeat-diverged applies only to run depth.")
    if args.original and (args.report or name not in (*QUEUES, *STAGES, "depth")):
        raise ValueError(f"{name}: --original applies only to MNIST training and FGSM evaluation.")
    if args.check and (name not in QUEUES or args.report):
        raise ValueError("--check applies only to queue runs.")
    if args.device and name not in ("clean2000", "clean60000", "mnist-clean", "mnist-fgsm", "depth"):
        raise ValueError(f"{name} has a fixed device.")
    if args.workers is not None:
        loaders = ("mnist-static", "mnist-fgsm", "mnist-switching", "mnist-passive", "depth")
        pools = ("mnist-replay", "mnist-step-size", "pruning-control", "xor-calibration", "xor-sweep", "xor-distractors")
        if name not in loaders + pools:
            raise ValueError(f"{name} does not support --workers.")
        if args.workers < (0 if name in loaders else 1):
            raise ValueError("Invalid worker count.")
    if args.resume and name not in (*QUEUES, "xor", "mnist-static", "mnist-switching",
                                    "mnist-switching-small", "mnist-passive", "depth"):
        raise ValueError(f"{name} does not support --resume.")
    if args.report and (args.resume or args.workers is not None or args.device):
        raise ValueError("Remove --resume, --workers and --device when requesting a report.")
    if args.measurements and (not args.report or args.input or name not in (
            "paper", "mnist-ablations", "xor", "xor-smoothing", "depth", *MEASUREMENT_REPORTS)):
        raise ValueError("Use --measurements for a reference report, separately from --input.")
    if args.input and name == "mnist-passive" and not args.report:
        raise ValueError("mnist-passive trains its own models. Use --input only for reports.")
    if args.input and name == "depth":
        raise ValueError("depth does not accept --input. Use --output DIR for a local depth study "
                         "or report depth --measurements ZIP_OR_FOLDER for Table S9.")
    if args.input and not args.report and name not in (*QUEUES, *STAGES, *CONTROLS):
        raise ValueError(f"{name} accepts --input only for analysis.")
    if args.input and args.report and name not in ("paper", *MEASUREMENT_REPORTS, *STAGES, *QUEUES,
                                                    "xor", "xor-smoothing", "xor-distractors",
                                                    "xor-sweep", "mnist-replay", "mnist-step-size"):
        raise ValueError(f"{name} does not support --input.")


def group_options(member: str, args: argparse.Namespace) -> argparse.Namespace:
    child = argparse.Namespace(**vars(args))
    child.experiment = member
    base = args.output or args.out or OUTPUT
    child.out = None
    shared = member in STAGES and member != "mnist-passive"
    folder = "ablations" if member == "mnist-ablations" else member
    child.output = base if shared else base / folder
    return child


def group_plan(plan: Plan, args: argparse.Namespace) -> None:
    earlier: set[str] = set()
    for member in plan.experiment.members:
        child = build_plan(REGISTRY[member], group_options(member, args), frozenset(earlier))
        plan.tasks.update({f"{member}/{k}": v for k, v in child.tasks.items()})
        if child.blockers:
            plan.blockers.append(f"{member}: {child.blockers[0]} (blockers: {len(child.blockers)})")
        else:
            earlier.add(member)
        plan.commands.extend(child.commands)
        units = "task" if len(child.tasks) == 1 else "tasks"
        plan.notes.append(f"{member}: {len(child.tasks)} {units}, seeds {child.seed_label}, "
                          f"{', '.join(child.models) or child.experiment.models} → {child.out}")
        if args.verbose and member in STAGES:
            plan.notes.extend(note for note in child.notes if note not in plan.notes)
    plan.notes.extend((
        "clean60000 → curvature, confidence, pruning-control. mnist-static → mnist-fgsm, frozen50.",
        "Figure S2 requires 25 complete static pairs. Reports use only this output tree.",
    ))
    for package in ("torch", "torchvision", "numpy", "scipy", "pandas", "matplotlib", "sklearn",
                    "PIL", "tqdm", "jinja2", "reportlab"):
        if find_spec(package) is None:
            plan.blockers.append(f"Missing Python package: {package}")


def build_plan(exp: Experiment, args: argparse.Namespace, predecessors: frozenset[str] = frozenset()) -> Plan:
    plan = selection(exp, args)
    plan.predecessors = predecessors
    name = exp.name
    if args.verbose:
        experiments.describe_reference(plan)
    if name == "depth" and args.measurements:
        if args.seeds or args.depths or args.variants:
            raise ValueError("An external depth report covers the complete Table S9.")
        report_plan(plan, args)
    elif name == "depth":
        from . import mnist_depth

        depths = tuple(parse_seeds(args.depths)) if args.depths else MNIST_DEPTHS
        if not set(depths) <= set(MNIST_DEPTHS):
            raise ValueError("Valid MNIST depths: 2, 4, 6 and 8.")
        plan.custom |= depths != MNIST_DEPTHS
        mnist_depth.configure(plan, args, depths)
    elif name == "mnist-step-size":
        runners.step_size(plan, args)
        for package in (("numpy", "scipy") if args.report else ("torch", "numpy", "scipy")):
            if find_spec(package) is None:
                plan.blockers.append(f"Missing Python package: {package}")
    elif (name in MEASUREMENT_REPORTS or args.report and (
            name in ("paper", *STAGES, *QUEUES) or args.input and name in (
                "xor", "xor-smoothing", "xor-sweep", "xor-distractors", "mnist-replay")
            or name in ("xor", "xor-smoothing") and (args.measurements or
                not (plan.out / "xor_seed0").exists() and not any(plan.out.glob("smoothing_xor__*"))))):
        report_plan(plan, args)
    elif exp.members:
        group_plan(plan, args)
    elif name in QUEUES:
        experiments.plan_queue(plan, args)
    elif name in STAGES:
        experiments.standalone(plan, args)
    elif name in COMPANION:
        runners.companion(plan, args)
    else:
        raise ValueError(f"Unknown protocol: {name}")
    return plan


def report_plan(plan: Plan, args: argparse.Namespace) -> None:
    name = plan.experiment.name
    local = args.input
    if name in STAGES or name == "mnist-experiments":
        local = local or plan.out
    if local and not args.input:
        plan.out = local / "report" / name
    supplied = args.measurements
    source = local or supplied
    origin = "local runs only" if local else "supplied measurements"
    outputs = "reconstruction.json, numerical tables and available figures"
    plan.experiment = replace(plan.experiment, members=(), implementation="astropc.analysis.paper",
                              dependencies=str(source or "Supplementary Data Sheet 1"), config=origin, hardware="CPU",
                              outputs=f"index.html, {outputs}" if name == "paper" else outputs)
    plan.record(name, (plan.out / "reconstruction.json").is_file(), plan.out.exists())
    flags = []
    if local:
        if not local.is_dir():
            plan.blockers.append(f"Expected a local run directory: {local}")
        flags = ["--input", local]
        if plan.seeds:
            flags.extend(("--seeds", *plan.seeds))
        if args.variants:
            flags.extend(("--models", *plan.models))
        plan.notes.append("Local runs only. Missing seed pairs are listed in reconstruction.json.")
    else:
        plan.notes.append("Rebuild from supplied measurements in Supplementary Data Sheet 1 without training.")
        if name == "paper":
            plan.require(runners.RATE_DATA / "manifest.csv", runners.RATE_SCRIPTS / "report.py")
            plan.notes.append("Tables 5 and S10 use the bundled Supplementary Data Sheet 2 measurements.")
            plan.notes.append("Table S9 and the two-sided exact McNemar test use 25 pairs per depth.")
        if name not in ("xor", "xor-smoothing", "depth", "mnist-curves"):
            plan.notes.append("Switching uses active state coupling 0.5.")
        if not supplied:
            plan.blockers.append("Provide --measurements ZIP_OR_FOLDER for Supplementary Data Sheet 1 "
                                 "or --input DIR for local runs.")
        else:
            flags.extend(("--measurements", supplied))
            if supplied.is_dir():
                plan.require(*(supplied / file for file in ("manifest.json", "manifest.csv", "README.md")))
            else:
                plan.require(supplied)
    plan.module("astropc.analysis.paper", name, "--out", plan.out, *flags)


def mnist_implementation() -> dict:
    """Ask the scientific interpreter which MNIST implementation this environment certifies."""
    result = subprocess.run([sys.executable, "-B", "-m", "reproduction.experiments.validation", "status", "--json"],
                            cwd=ROOT, capture_output=True, text=True)
    try:
        resolution = json.loads(result.stdout.strip().splitlines()[-1])
        if resolution["implementation"] in ("optimized", "original"):
            return resolution
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        pass
    return dict(implementation="original", reason="validation status unavailable in this interpreter")


def dispatch(plan: Plan, args: argparse.Namespace, *, locked: Path | None = None) -> int:
    name = plan.experiment.name
    plan.show(args.verbose)
    if args.plan:
        return 0
    if plan.blockers:
        raise ValueError("Incompatible dependencies or run state. No tasks started.")
    if plan.before_run is not None:
        plan.before_run()
    if not args.report and (plan.experiment.members or name == "mnist-passive" and plan.commands):
        try:
            experiments.queue.check_machine(TESTING)
        except (ImportError, RuntimeError) as exc:
            raise ValueError(f"{name}: preflight failed before training: {exc}") from exc
    # The group owns the study directory until its final report is published.
    # Queue and depth workers acquire their own locks in their subdirectories.
    shared_output = bool(plan.experiment.members) or name in STAGES or name.startswith("xor") or name == "mnist-step-size"
    if shared_output and not args.report and plan.commands and plan.out != locked:
        plan.out.mkdir(parents=True, exist_ok=True)
        with experiments.queue.run_lock(plan.out):
            return execute(plan, args)
    return execute(plan, args)


def execute(plan: Plan, args: argparse.Namespace) -> int:
    name = plan.experiment.name
    if plan.experiment.members:
        diverged = False
        for member in plan.experiment.members:
            child = group_options(member, args)
            member_plan = build_plan(REGISTRY[member], child)
            code = dispatch(member_plan, child, locked=plan.out)
            if code == divergence.EXIT_CODE and member_plan.failures:
                diverged = True  # recorded divergences end only their own trainings
            elif code:
                return code
        from .analysis.paper import local_report
        local_report(plan.out, plan.out / "report", "paper")
        return divergence.EXIT_CODE if diverged else 0
    if args.report and name not in ("paper", *MEASUREMENT_REPORTS, *QUEUES, *STAGES, "depth", "xor",
                                    "xor-smoothing", "xor-sweep", "xor-distractors", "mnist-replay",
                                    "replay-traces", "replay-fgsm", "mnist-step-size"):
        raise ValueError(f"{name}: no dedicated report. Use status {name} to check progress.")
    if (name in QUEUES and not args.report and all(v == "completed" for v in plan.tasks.values())
            and not (args.check or any("--input" in c for c in plan.commands))):
        print("Queue already complete. No training or preflight.")
        plan.commands.clear()
    if (not args.report and plan.commands and not args.check
            and name in (*QUEUES, *STAGES, *CONTROLS, "mnist-replay", "mnist-step-size")):
        prepare_mnist(RAW)
    worker = str(experiments.queue.WORKER)
    if any(command[0] == worker for command in plan.commands):
        # The queue launcher resolves its own tasks; standalone stages are resolved here, once.
        resolution = mnist_implementation()
        print(f"MNIST implementation: {resolution['implementation']} — {resolution['reason']}", flush=True)
        if resolution["implementation"] != "optimized":
            plan.commands = [command[1:] if command[0] == worker else command for command in plan.commands]
    if name == "curvature":
        plan.out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
    sys.stdout.flush()
    with ExitStack() as stack:
        for index, original in enumerate(plan.commands):
            command = original.copy()
            training = plan.trainings.get(index)
            evaluation = plan.evaluations.get(index)
            inputs = evaluation.inputs() if evaluation is not None else None
            if training is not None and training.stage == "static50":
                experiments.queue.check_static_state(training.attempt / "data", training.seed,
                                                   training.models, resume=True)
            if evaluation is not None:
                experiments.queue.check_static_state(evaluation.static, evaluation.seed,
                                                   evaluation.models, resume=False)
            if name in CONTROLS:
                from reproduction.experiments.checkpoints import check_weights

                folder = args.input
                if not folder:
                    folder = Path(stack.enter_context(TemporaryDirectory(prefix="astro-pc-weights-")))
                    runners.clean_weights(plan.out.parent, folder, plan.seeds)
                    flag = "--checkpoints" if name == "curvature" else "--weights"
                    command[command.index(flag) + 1] = str(folder)
                check_weights(folder, ("Astro-PC",) if name == "pruning-control" else ("PC", "Astro-PC"), plan.seeds)
            if name == "frozen50":
                Path(command[command.index("--out") + 1]).parent.mkdir(parents=True, exist_ok=True)
            result = subprocess.run([sys.executable, "-u", *command], cwd=ROOT, env=env)
            isolated = plan.isolated.get(index)
            if result.returncode == divergence.EXIT_CODE and isolated is not None:
                # Only a validated record isolates the failure; otherwise the error stops the queue.
                try:
                    record = isolated.record()
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    summarize(plan)
                    raise ValueError(f"{isolated.key}: exit code {result.returncode} without a valid "
                                     f"divergence record: {exc}") from exc
                plan.failures.append((isolated, record))
                print(f"{isolated.key}: numerical divergence ({divergence.describe(record)}). "
                      "Independent tasks continue.", flush=True)
                continue
            if result.returncode:
                summarize(plan)
                return result.returncode
            if training is not None:
                experiments.queue.results(training.stage, training.seed, training.attempt,
                                        models=training.models, device=args.device or "cpu")
                training.finish()
            if evaluation is not None and inputs is not None:
                evaluation.finish(inputs)
    if not args.report and not args.check:
        finish_report(plan, args)
    summarize(plan)
    return divergence.EXIT_CODE if plan.failures else 0


def finish_report(plan: Plan, args: argparse.Namespace) -> None:
    name = plan.experiment.name
    if name == "depth":
        from . import mnist_depth
        from .analysis.mnist_depth import report
        depths = tuple(parse_seeds(args.depths)) if args.depths else MNIST_DEPTHS
        jobs = mnist_depth.grid(depths, plan.seeds, plan.models)
        options = argparse.Namespace(**vars(args))
        options.report = True
        with mnist_depth.study_lock(plan.out):
            selection = mnist_depth.inspect(plan.out, jobs, options)
            if selection.errors:
                raise ValueError("; ".join(selection.errors))
            if selection.curves or selection.diverged:
                report(plan.out, selection, jobs)
    if name in (*QUEUES, *STAGES):
        from .analysis.paper import local_report
        base = plan.out.parent if name == "mnist-ablations" else plan.out
        if base.is_dir():
            local_report(base, base / "report" / name, name, plan.seeds, plan.models if args.variants else ())
            if name in ("mnist-switching", "mnist-switching-small") and all(
                    (base / stage).is_dir() for stage in ("switch60000", "switch512")):
                local_report(base, base / "report/returns", "returns")
            if name in STAGES and name != "mnist-passive" and all((base / stage).is_dir() for stage in experiments.queue.TITLES):
                local_report(base, base / "report/matched25", "matched25")
    if name in (*CONTROLS, "mnist-replay", "xor-distractors", "xor-sweep"):
        runners.record_protocol(plan)
    if name in ("xor-distractors", "mnist-replay"):
        from .analysis.paper import companion_table
        companion_table(plan.out, name, plan.out)


def summarize(plan: Plan) -> None:
    if not plan.failures:
        return
    print(f"Summary of numerical divergences: {len(plan.failures)}. "
          "These runs have no final result and no imputed values.")
    for task, record in plan.failures:
        print(f"  {task.key}: {divergence.describe(record)}")
        print(f"    Record: {task.path}")
        for blocked in task.blocks:
            print(f"    Blocked: {blocked}")
    print("Repeat them from scratch with --repeat-diverged. --resume does not repeat divergences; "
          "failed runs are kept.", flush=True)


def path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def experiment_name(name: str) -> str:
    if name not in REGISTRY:
        raise argparse.ArgumentTypeError(f"Unknown experiment {name!r}. Run 'python -m astropc list'.")
    return name


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="python -m astropc", description=__doc__, allow_abbrev=False)
    sub = cli.add_subparsers(dest="action", required=True)
    listing = sub.add_parser("list", help="List experiments or show details for one name")
    listing.add_argument("experiment", nargs="?", type=experiment_name, metavar="EXPERIMENT")
    audit = sub.add_parser("audit", allow_abbrev=False, help="Check MNIST archives and receipts without writing files")
    audit.add_argument("experiment", choices=QUEUES)
    audit.add_argument("--seeds", nargs="+", action="extend", help="Seed selection (default 0-24)")
    audit.add_argument("--results", "--archive", dest="sources", type=path, action="append",
                       help="Queue, archive directory or ZIP file. Repeat to combine sources")
    audit.add_argument("--comparators", type=path, action="append", help="Sources from the comparison queue (repeatable)")
    check = sub.add_parser("validate", allow_abbrev=False,
                           help="Validate the optimized MNIST implementation and record a local receipt")
    check.add_argument("--status", action="store_true", help="Show which implementation this environment selects")
    check.add_argument("--quick", action="store_true", help="Run unit and minibatch checks without writing a receipt")
    check.add_argument("--full", action="store_true", help="Include the 60,000-image CPU training check")
    check.add_argument("--replay", type=path, metavar="QUEUE",
                       help="Replay accepted tasks in a temporary directory and compare results bit for bit")
    check.add_argument("--tasks", nargs="+", help="Task IDs to replay (default all accepted tasks)")
    check.add_argument("--seeds", nargs="+", action="extend", help="Seeds to replay, e.g. 5-6")
    check.add_argument("--stages", help="Stages to replay, e.g. static50,fgsm50,switch60000")
    check.add_argument("--scratch", type=path, help="Parent directory for temporary outputs")
    check.add_argument("--keep", action="store_true", help="Keep the outputs after comparison")
    for action, summary in (("run", "Plan or run an experiment"), ("report", "Generate a report without training"),
                            ("status", "Check progress without running any tasks")):
        cmd = sub.add_parser(action, allow_abbrev=False, help=summary)
        cmd.add_argument("experiment", type=experiment_name, metavar="EXPERIMENT")
        cmd.add_argument("--seeds", "--seed", nargs="+", action="extend", help="Seed IDs or ranges. Main panels 0-24, passive controls 0-4, XOR diagnostic 0.")
        cmd.add_argument("--variants", nargs="+", action="extend", help="Variant names separated by commas or spaces")
        cmd.add_argument("--depths", nargs="+", action="extend", help="MNIST hidden layer counts for depth (default 2,4,6,8)")
        cmd.add_argument("--plan", action="store_true", help="Preview the selection without training or writing files")
        cmd.add_argument("--verbose", action="store_true", help="Show task IDs and status")
        cmd.add_argument("--report-only", action="store_true", help="Request a report without training")
        cmd.add_argument("--input", "--trained_dir", type=path, help="Input data directory, weights or queue. Reports never fill missing local pairs from references.")
        cmd.add_argument("--measurements", type=path, help="Frontiers Supplementary Data Sheet 1 ZIP or extracted Astro-PC-data directory")
        outputs = cmd.add_mutually_exclusive_group()
        outputs.add_argument("--output", "--out_dir", type=path, help="Local output directory (base directory for MNIST)")
        outputs.add_argument("--out", type=path, help=argparse.SUPPRESS)
        cmd.add_argument("--device", choices=("cpu", "cuda"), help="Select a device when the protocol permits")
        cmd.add_argument("--workers", "--num_workers", type=int, help="Data loader or process pool size")
        cmd.add_argument("--resume", action="store_true", help="Resume a compatible interrupted run. Queues resume automatically")
        cmd.add_argument("--repeat-diverged", action="store_true",
                         help="depth: repeat numerically diverged fits from scratch, keeping the failed runs")
        cmd.add_argument("--original", action="store_true",
                         help="Use the 2db791e training engine. Active MNIST coupling remains 0.5.")
        cmd.add_argument("--check", action="store_true", help="Check CUDA and write environment metadata before training")
    return cli


def validation_command(args: argparse.Namespace) -> list[str]:
    """Translate `validate` into the validation module, run by the scientific interpreter."""
    module = ["-B", "-m", "reproduction.experiments.validation"]
    replay_only = (args.tasks, args.seeds, args.stages)
    if args.status:
        if args.replay or args.quick or args.full or any(replay_only) or args.scratch or args.keep:
            raise ValueError("--status cannot be combined with other options.")
        return [*module, "status"]
    if args.replay:
        if args.quick or args.full:
            raise ValueError("--quick and --full cannot be used with --replay.")
        command = [*module, "replay", "--queue", str(args.replay)]
        if args.tasks:
            command.extend(("--tasks", *args.tasks))
        if args.seeds:
            command.extend(("--seeds", ",".join(map(str, parse_seeds(args.seeds)))))
        if args.stages:
            command.extend(("--stages", args.stages))
    else:
        if any(replay_only):
            raise ValueError("--tasks, --seeds and --stages require --replay QUEUE.")
        if args.quick and args.full:
            raise ValueError("Choose either --quick or --full.")
        command = [*module, "run", *(["--quick"] if args.quick else []), *(["--full"] if args.full else [])]
    if args.scratch:
        command.extend(("--scratch", str(args.scratch)))
    if args.keep:
        command.append("--keep")
    return command


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.action == "validate":
            command = validation_command(args)
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
            return subprocess.run([sys.executable, *command], cwd=ROOT, env=env).returncode
        if args.action == "audit":
            from .audit import Audit

            seeds = parse_seeds(args.seeds) if args.seeds else list(REGISTRY[args.experiment].selectable)
            ablations = args.experiment == "mnist-ablations"
            audit = Audit()
            audit.cohort(args.sources or [OUTPUT], seeds, ablations)
            if args.comparators:
                audit.cohort(args.comparators, seeds, not ablations, comparator=True)
            return audit.report()
        if args.action == "list":
            if args.experiment:
                exp = REGISTRY[args.experiment]
                for field, value in vars(exp).items():
                    if value and field != "selectable":
                        print(f"{field}: {value}")
            else:
                for exp in REGISTRY.values():
                    print(f"{exp.name:23} {exp.description}")
            return 0
        if args.action == "status":
            args.plan = True
        args.report = args.action == "report" or args.report_only
        validate_options(args.experiment, args)
        return dispatch(build_plan(REGISTRY[args.experiment], args), args)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        cli.error(str(exc))
