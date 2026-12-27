"""Run the paired MNIST tasks sequentially and record local progress."""
import argparse
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from datetime import datetime
import errno
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from uuid import uuid4
from zipfile import BadZipFile, Path as ZipPath, ZipFile, ZIP_DEFLATED
import zlib

if __package__:
    from . import records
else:
    import records

EXPERIMENTS_DIR = Path(__file__).resolve().parent
WORKER = EXPERIMENTS_DIR / "worker.py"
LOCK_FILE = "run.lock"
ROOT = EXPERIMENTS_DIR.parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "experiments"
PANEL = tuple(range(25))
PAIR = ("pc_K0", "full_astro_pc")
THREE = (*PAIR, "passive_astro_pc")
CONTEXTS = records.CONTEXTS
TITLES = {
    "clean2000": "Clean MNIST, 2,000 images",
    "clean60000": "Clean MNIST, 60,000 images",
    "static50": "Static MNIST, 50 epochs",
    "fgsm50": "FGSM evaluation at epoch 50",
    "frozen50": "Final weight evaluation",
    "switch512": "Context switching, 512 images",
    "switch60000": "Context switching, 60,000 images",
}


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_text(path, text):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def has_outputs(folder: Path) -> bool:
    """The OS releases a run lock on exit, but its file can remain in an empty study."""
    return folder.exists() and any(path.name != LOCK_FILE for path in folder.iterdir())


@contextmanager
def run_lock(folder):
    if (folder / "fila.lock").exists() or (folder / "tarefas").is_dir():
        raise ValueError(f"{folder} uses an older queue format. Choose a fresh --output directory.")
    # The OS releases this lock even when the launcher is terminated.
    with (folder / LOCK_FILE).open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            raise BlockingIOError(f"Another run is already using {folder}.") from exc
        yield


ABLATIONS = ("pc_memory_K2", "astro_gain_only", "astro_gain_state_coupling",
             "astro_gain_state_coupling_leakage")


def plan(seeds, ablations=False, variants=None):
    if ablations:
        for seed in seeds:
            for model in ABLATIONS:
                if variants is not None and model not in variants:
                    continue
                for stage in ("static50", "fgsm50", "switch60000"):
                    yield stage, seed, model
        return
    for stage in ("clean2000", "clean60000"):
        for seed in seeds:
            yield stage, seed, None
    for seed in seeds:
        for stage in ("static50", "fgsm50", "frozen50"):
            yield stage, seed, None
    for stage in ("switch512", "switch60000"):
        for seed in seeds:
            yield stage, seed, None


def key(stage, seed, model=None):
    return f"{stage}-seed{seed:02}" + (f"-{model}" if model else "")


def models_for(stage, variant):
    if variant:
        return (variant,)
    return THREE if stage in ("switch512", "switch60000") else PAIR


def command(stage, seed, testing, attempt, static, variant=None, *, models=None, optimized=False):
    """The original stage invocation; `optimized` runs the same stage through the validated worker."""
    if models is None:
        models = models_for(stage, variant)
    optimized = optimized and stage != "frozen50"
    if optimized and testing.resolve() != (EXPERIMENTS_DIR / "testing").resolve():
        raise ValueError("The optimized worker requires the bundled testing tree.")
    worker = [WORKER] if optimized else []
    vendor = testing / "training/vendor"
    raw = ROOT / "data/MNIST/raw"
    dest = attempt / "data"
    if stage in ("clean2000", "clean60000"):
        short = stage == "clean2000"
        return [*worker, testing / "training/run_mnist.py", "--data", raw, "--download", "--device", "cpu",
                "--threads", "1", "--per-class", "200" if short else "0", "--epochs", "3" if short else "1",
                "--seeds", seed, "--out", dest, *([] if short else ["--fgsm", ".05", "--checkpoints", dest / "weights"])]
    if stage == "switch512":
        return [*worker, EXPERIMENTS_DIR / "extend_context_512.py", "--testing", testing, "--data", raw,
                "--out", dest, "--seeds", seed, *(["--variants", *models] if tuple(models) != THREE else [])]
    if stage == "frozen50":
        return [testing / "training/evaluate_original.py", "--data", raw, "--upstream", vendor,
                "--out", attempt / "frozen_epoch50.csv", *(static / "runs" / f"{m}__seed{seed}" for m in PAIR)]
    shared = ["--seeds", seed, "--batch_size", 64, "--num_workers", 2]
    corruptions = ["--gaussian_std", .275, "--motion_kernel", 11, "--pixel_size", 5, "--brightness_delta", .25]
    if stage == "static50":
        return [*worker, vendor / "exp_static_corruptions.py", "--out_dir", dest, "--epochs", 50,
                "--variants", ",".join(models), "--corruption_seed", 12345, *shared, *corruptions]
    if stage == "fgsm50":
        return [*worker, vendor / "exp_fgsm.py", "--trained_dir", static, "--out_dir", dest,
                "--variants", ",".join(models), "--epsilons", "0,0.01,0.02,0.03,0.04,0.05", "--device", "cuda", *shared]
    return [*worker, EXPERIMENTS_DIR / "switch_protocol.py", vendor, "--out_dir", dest, "--context_task", "corruption",
            "--context_sequence", ",".join(CONTEXTS), "--variants", ",".join(models), "--block_epochs", 2,
            "--cycles", 3, "--context_scale", 1, *shared, *corruptions]


def checked_csv(path, seed, columns, expected, numeric):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        if not {"seed", *columns, *numeric}.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError(f"Missing or duplicate columns in {path.name}")
        rows = list(reader)
    actual = [tuple(r[c] for c in columns) for r in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError(f"Incomplete or duplicate grid in {path.name}")
    for i, row in enumerate(rows, 2):
        if None in row or None in row.values() or row["seed"] != str(seed):
            raise ValueError(f"Invalid seed or row in {path.name}:{i}")
        if any(row.get(flag, "0") != "0" for flag in ("failed", "imputed_after_failure")):
            raise ValueError(f"Failed or imputed measurement in {path.name}:{i}")
        for field in numeric:
            value = float(row[field])
            accuracy = field in ("accuracy", "train_acc", "test_acc")
            if not math.isfinite(value) or value < 0 or (accuracy and value > 1):
                raise ValueError(f"Invalid value for {field} in {path.name}:{i}: {value}")
    return rows


def static_epochs(run, seed):
    return checked_csv(run / "metrics.csv", seed, ("epoch",), {(str(i),) for i in range(1, 51)},
                       ("train_loss", "test_loss", "train_acc", "test_acc", "epoch_mean_dW_rms"))


def results(stage, seed, attempt, variant=None, *, models=None, device="cpu"):
    """Select the scientific records, leaving large diagnostics and weights on the worker."""
    if models is None:
        models = models_for(stage, variant)
    data = attempt / "data"
    if stage in ("clean2000", "clean60000"):
        epochs = 3 if stage == "clean2000" else 1
        grid = {(m, str(i), s) for m in ("PC", "Astro-PC") for i in range(epochs + 1) for s in ("train", "test")}
        if stage == "clean60000":
            grid.update((m, "1", "fgsm_test_eps_0.05") for m in ("PC", "Astro-PC"))
        path = data / "metrics.csv"
        rows = checked_csv(path, seed, ("model", "epoch", "split"), grid, ("ce", "accuracy"))
        short = stage == "clean2000"
        for row in rows:
            n = (2000 if short else 60000) if row["split"] == "train" else 10000
            if row.get("n") != str(n) or row.get("updates") != str(int(row["epoch"]) * (32 if short else 938)):
                raise ValueError(f"{stage}: inconsistent n or updates in {path.name}")
        records.check_clean(data / "protocol.json", stage, seed, device)
        return [path, data / "protocol.json"]
    if stage == "frozen50":
        path = attempt / "frozen_epoch50.csv"
        grid = {(f"{m}__seed{seed}", "50", s) for m in PAIR for s in ("train", "test")}
        rows = checked_csv(path, seed, ("run", "epoch", "split"), grid, ("frozen_ce", "accuracy"))
        if any(r.get("n") != ("60000" if r["split"] == "train" else "10000") for r in rows):
            raise ValueError(f"frozen50: inconsistent n in {path.name}")
        return [path]
    if stage == "fgsm50":
        path = data / "fgsm_mnist_raw_results.csv"
        grid = {(m, str(e / 100)) for m in models for e in range(6)}
        checked_csv(path, seed, ("model_name", "epsilon"), grid, ("test_acc", "test_loss"))
        if (data / "manifest.json").is_file():
            records.check_design(data / "manifest.json", stage, seed, models)
        return [path]
    if stage == "static50":
        path = data / "corrupted_mnist_raw_results.csv"
        scores = checked_csv(path, seed, ("model_name", "corruption"), {(m,c) for m in models for c in CONTEXTS},
                             ("test_acc", "test_loss"))
        records.check_design(data / "manifest.json", stage, seed, models)
        files = [path, data / "manifest.json"]
        for model in models:
            run = data / "runs" / f"{model}__seed{seed}"
            cfg = records.static_run(run, seed, model)
            history = static_epochs(run, seed)
            records.check_history(history, cfg, run.name)
            final, = (r for r in history if r["epoch"] == "50")
            clean, = (r for r in scores if r["model_name"] == model and r["corruption"] == "clean")
            if any(float(final[k]) != float(clean[k]) for k in ("test_acc", "test_loss")):
                raise ValueError(f"Epoch 50 differs from clean: {run.name}")
            files.extend(run / name for name in ("config.json", "status.json", "metrics.csv"))
        return files
    if stage not in ("switch512", "switch60000"):
        raise ValueError(f"Unknown MNIST stage: {stage}")
    small = stage == "switch512"
    path = data / (f"context_seed_{seed}.csv" if small else "context_eval_metrics.csv")
    grid = {(m, str(b), CONTEXTS[(b-1) % 5], c) for m in models for b in range(1,16) for c in CONTEXTS}
    rows = checked_csv(path, seed, ("model_name", "block_index", "trained_context", "eval_context"), grid,
                       ("test_acc", "test_loss"))
    for row in rows:
        if small:
            if row.get("n_test") != "1000" or int(row["correct"]) / 1000 != float(row["test_acc"]):
                raise ValueError("Inconsistent switch512 accuracy or n_test")
        elif row.get("global_epoch") != str(2 * int(row["block_index"])):
            raise ValueError("Inconsistent switch60000 global_epoch")
    manifest = data / ("protocol.json" if small else "context_manifest.json")
    records.check_design(manifest, stage, seed, models)
    return [path, manifest]


@dataclass(frozen=True)
class Training:
    stage: str
    seed: int
    models: tuple[str, ...]
    attempt: Path

    def inputs(self) -> dict:
        data = self.attempt / "data"
        if self.stage == "clean60000":
            return records.clean_inputs(data, self.seed)
        return records.training_inputs(data, self.seed, self.models)

    def verify(self) -> None:
        records.verify_inputs(self.attempt / "data", self.inputs())

    def finish(self) -> Path:
        path = self.attempt / "training.json"
        atomic_text(path, json.dumps(self.inputs(), indent=2))
        return path


@dataclass(frozen=True)
class Evaluation:
    stage: str
    seed: int
    models: tuple[str, ...]
    static: Path
    attempt: Path

    def inputs(self) -> dict:
        inputs = records.training_inputs(self.static, self.seed, self.models)
        records.verify_inputs(self.static, inputs)
        return inputs

    def evidence(self) -> dict:
        result, = results(self.stage, self.seed, self.attempt, models=self.models)
        records.check_clean_pair(self.static, result, self.stage, self.seed, self.models)
        return dict(stage=self.stage, inputs=self.inputs(), result=records.digest(result))

    def finish(self, inputs: dict) -> None:
        record = self.evidence()
        if record["inputs"] != inputs:
            raise ValueError(f"Training inputs changed during {self.stage}: {self.static}")
        atomic_text(self.attempt / "evaluation.json", json.dumps(record, indent=2))

    def verify(self) -> None:
        path = self.attempt / "evaluation.json"
        if not path.is_file() or records.read_record(path) != self.evidence():
            raise ValueError(f"Unverified {self.stage} inputs or results: {path}. Choose a fresh --output.")


def last_line(log):
    if not log.is_file():
        return ""
    with log.open("rb") as file:
        file.seek(max(0, log.stat().st_size - 4000))
        lines = file.read().decode("utf-8", errors="replace").strip().splitlines()
    return lines[-1][-260:] if lines else ""


def training_progress(stage, seed, attempt, line, variant=None):
    if stage not in ("static50", "switch60000"):
        return line
    records = []
    for model in models_for(stage, variant):
        run = (attempt / "data/runs" / f"{model}__seed{seed}" if stage == "static50"
               else attempt / "data" / model)
        try:
            status = json.loads((run / "status.json").read_text(encoding="utf-8"))
            unit = (f"epoch {status['last_completed_epoch']}/50" if stage == "static50"
                    else f"block {status['completed_block']}/15")
        except (OSError, ValueError, KeyError):
            continue
        records.append(f"{model}: {unit}")
    return "\n".join([*records, line])


class Progress:
    def __init__(self, out, total):
        self.out, self.total = out, total
        self.done = 0
        self.failures = {}

    def update(self, state, task="", detail=""):
        body = (f"Astro-PC | {state}\nLast updated: {now()}\n"
                f"Completed: {self.done}/{self.total} tasks (protocol or evaluation × seed)\n"
                f"Task: {task or '—'}\n{detail}\n")
        if self.failures:
            body += "\nUnfinished tasks:\n" + "\n".join(f"{k}: {v}" for k,v in self.failures.items()) + "\n"
        atomic_text(self.out / "progress.txt", body)


def check_static_state(data: Path, seed: int, models: tuple[str, ...], *, resume: bool) -> None:
    runs = [data / "runs" / f"{model}__seed{seed}" for model in models]
    if resume:
        runs = [run for run in runs if run.exists()]
    if runs:
        result = subprocess.run([sys.executable, "-B", EXPERIMENTS_DIR / "checkpoints.py",
                                 "resume" if resume else "evaluate", *runs], cwd=ROOT)
        if result.returncode:
            raise ValueError(f"Invalid static50 checkpoint in {data}; use a fresh output.")


def copy_static_resume(folder: Path, attempt: Path, seed: int, models: tuple[str, ...]) -> None:
    for model in models:
        relative = Path("data", "runs", f"{model}__seed{seed}")
        candidates = []
        for previous in folder.glob("attempt-*"):
            run = previous / relative
            if not (run / "checkpoints/checkpoint_last.pt").is_file():
                continue
            try:
                if previous.is_symlink() or not run.resolve().is_relative_to(previous.resolve()):
                    raise ValueError(f"Invalid resume source: {run}")
                epoch = records.resume_epoch(run, seed, model, 2)
                if epoch == 50:
                    static_epochs(run, seed)
            except (OSError, KeyError, ValueError, csv.Error) as exc:
                print(f"Rejected resume candidate {run}: {exc}", flush=True)
                continue
            candidates.append((epoch, previous))
        for epoch, previous in sorted(candidates, reverse=True):
            try:
                check_static_state(previous / "data", seed, (model,), resume=True)
            except ValueError as exc:
                print(f"Rejected resume candidate {previous}: {exc}", flush=True)
                continue
            source = previous / relative
            print(f"Resuming static50: {source}, epoch {epoch}. State and RNG verified.", flush=True)
            shutil.copytree(source, attempt / relative)
            break


def execute(args, attempt, report):
    log = attempt / "training.log"
    with log.open("wb") as stream:
        process = subprocess.Popen([sys.executable, "-u", *map(str,args)], cwd=ROOT, stdout=stream,
                                   stderr=subprocess.STDOUT, env={**os.environ, "MPLBACKEND":"Agg",
                                                                  "PYTHONIOENCODING":"utf-8"})
        try:
            while True:
                try:
                    code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    report(last_line(log))
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
    if code:
        raise RuntimeError(f"Process exited with code {code}. {last_line(log)}")


def accepted_attempt(out, name):
    match = records.TASK.fullmatch(name)
    if not match or match[1] not in TITLES:
        raise ValueError(f"Invalid task: {name}")
    receipt = out / "tasks" / name / "completed.json"
    path = out / "archives" / (name + ".zip")
    if not receipt.is_file():
        if path.exists():
            raise ValueError(f"ZIP without a local receipt: {name}. Use audit or choose another output directory.")
        return None
    if not path.is_file():
        raise ValueError(f"Missing local archive for {name}")
    stage, seed, variant = match[1], int(match[2]), match[3]
    try:
        with ZipFile(path) as archive:
            records.check_archive(archive)
            attempt = records.receipt_attempt(out, name, archive)
            if attempt is None:
                raise ValueError(f"Missing receipt: {name}")
            root = ZipPath(archive)
            if "environment.json" in archive.namelist():
                records.recorded_worker(records.read_record(root / "environment.json"))
            for file in results(stage, seed, root, variant):
                if not file.is_file():
                    raise ValueError(f"{name}: missing {file.name}")
            bound = "evaluation.json" in archive.namelist()
            if "archive_sha256" in records.read_record(receipt):
                if stage in ("fgsm50", "frozen50") and not bound:
                    raise ValueError(f"Missing evaluation evidence: {name}")
                if stage in ("clean60000", "static50") and "training.json" not in archive.namelist():
                    raise ValueError(f"Missing training evidence: {name}")
    except (BadZipFile, EOFError, zlib.error, csv.Error) as exc:
        raise ValueError(f"Invalid archive for {name}: {exc}") from exc
    if stage in ("fgsm50", "frozen50"):
        source = accepted_attempt(out, key("static50", seed, variant))
        if source is None:
            raise ValueError(f"{name}: missing accepted static50 attempt")
        models = models_for(stage, variant)
        if bound:
            Evaluation(stage, seed, models, source / "data", attempt).verify()
        else:
            # An export without a checkpoint digest cannot establish checkpoint identity.
            result, = results(stage, seed, attempt, variant)
            records.check_clean_pair(source / "data", result, stage, seed, models)
    return attempt


def standalone_source(base: Path, stage: str, seed: int, variant: str | None,
                      static: Path | None) -> Path | None:
    """Only a complete, independently verified task can be imported into a queue."""
    root = base / variant if variant and (base / variant).is_dir() else base
    attempt = root / stage / f"seed-{seed}"
    if not attempt.is_dir():
        return None
    models = models_for(stage, variant)
    if variant:
        field, name = (("selected_variants", "context_manifest.json") if stage == "switch60000"
                       else ("variants", "manifest.json"))
        if records.read_record(attempt / "data" / name)[field] != [variant]:
            return None
    results(stage, seed, attempt, variant)
    if stage in ("static50", "clean60000"):
        Training(stage, seed, models, attempt).verify()
    if stage in ("fgsm50", "frozen50"):
        if static is None:
            raise ValueError(f"Missing matching static50 for {attempt}")
        Evaluation(stage, seed, models, static / "data", attempt).verify()
    return attempt


def import_task(source: Path, attempt: Path, stage: str, seed: int, variant: str | None) -> None:
    paths = results(stage, seed, source, variant)
    if stage == "static50":
        for model in models_for(stage, variant):
            paths.append(source / "data/runs" / f"{model}__seed{seed}/checkpoints/checkpoint_last.pt")
    if stage == "clean60000":
        paths.extend(source / "data/weights" / f"{name}-seed{seed}.pt" for name in ("PC", "Astro-PC"))
    for path in paths:
        target = attempt / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if records.digest(target) != records.digest(path):
            raise ValueError(f"Imported bytes differ from {path}")
    if stage in ("static50", "clean60000") and (source / "training.json").exists():
        records.verify_inputs(source / "data", Training(stage, seed, models_for(stage, variant), attempt).inputs())


def run_tasks(testing, out, seeds, ablations=False, variants=None, *, optimized=False, reuse=None):
    jobs = list(plan(seeds, ablations, variants))
    exports = out / "archives"
    exports.mkdir(exist_ok=True)
    progress = Progress(out, len(jobs))
    accepted = {}
    for stage, seed, variant in jobs:
        name = key(stage, seed, variant)
        attempt = accepted_attempt(out, name)
        if attempt is not None:
            accepted[name] = attempt
    progress.done = len(accepted)
    try:
        for stage, seed, variant in jobs:
            name = key(stage, seed, variant)
            if name in accepted:
                continue
            static = accepted.get(key("static50", seed, variant))
            if stage in ("frozen50","fgsm50") and static is None:
                progress.failures[name] = "Waiting for the matching 50-epoch run."
                continue
            folder = out / "tasks" / name
            folder.mkdir(parents=True, exist_ok=True)
            label = f"{TITLES[stage]} | seed {seed}" + (f" | {variant}" if variant else "")
            source = standalone_source(reuse, stage, seed, variant, static) if reuse else None
            for retry in range(2):
                attempt = folder / ("attempt-" + uuid4().hex[:12])
                attempt.mkdir()
                display = f"{label} | attempt {retry+1}/2"
                progress.update("Running", display, "Starting.")
                print(f"{now()}  {display}", flush=True)
                try:
                    models = models_for(stage, variant)
                    if source is None and retry == 0 and stage == "static50":
                        copy_static_resume(folder, attempt, seed, models)
                    evaluation = (Evaluation(stage, seed, models, static / "data", attempt)
                                  if static is not None and stage in ("fgsm50", "frozen50") else None)
                    inputs = evaluation.inputs() if evaluation is not None else None
                    if source is not None:
                        print(f"Importing without retraining: {source}", flush=True)
                        import_task(source, attempt, stage, seed, variant)
                    else:
                        if evaluation is not None:
                            check_static_state(evaluation.static, seed, models, resume=False)
                        args = command(stage, seed, testing, attempt, static / "data" if static else None, variant,
                                       optimized=optimized)
                        execute(args, attempt, lambda line: progress.update(
                            "Running", display, training_progress(stage, seed, attempt, line, variant)))
                    files = results(stage, seed, attempt, variant)
                    if stage in ("clean60000", "static50"):
                        files.append(Training(stage, seed, models, attempt).finish())
                    if evaluation is not None and inputs is not None:
                        evaluation.finish(inputs)
                        if source is not None and records.read_record(source / "evaluation.json") != evaluation.evidence():
                            raise ValueError(f"Evaluation differs from {source}")
                        files.append(attempt / "evaluation.json")
                    archive = exports / f"{name}.zip"
                    temp = archive.with_suffix(".tmp")
                    with ZipFile(temp, "w", ZIP_DEFLATED) as zipped:
                        for path in files:
                            zipped.write(path, path.relative_to(attempt))
                        if source is not None:
                            zipped.writestr("environment.json", json.dumps({"imported": True}))
                        elif stage == "frozen50":
                            env = records.read_record(out / "environment.json")
                            env["mnist_worker"] = "original"
                            env.pop("mnist_validation", None)
                            env.pop("optimized_sha256", None)
                            zipped.writestr("environment.json", json.dumps(env))
                        else:
                            zipped.write(out / "environment.json", "environment.json")
                    temp.replace(archive)
                    atomic_text(folder / "completed.json", json.dumps({
                        "attempt": attempt.name, "finished": now(), "archive_sha256": records.digest(archive)}))
                except (OSError, ValueError, KeyError, TypeError, RuntimeError, csv.Error) as exc:
                    error = str(exc)
                    atomic_text(attempt / "error.txt", error)
                    progress.update("Attempt failed", display, error)
                    print(f"{display}: {error}", flush=True)
                    if retry == 1:
                        progress.failures[name] = error
                    continue
                accepted[name] = attempt
                progress.done += 1
                progress.update("Running", label, "Result saved.")
                break
        state = "Completed with failures" if progress.failures else "Completed"
        progress.update(state)
        print(f"{state}: {progress.done}/{len(jobs)}. {out / 'progress.txt'}", flush=True)
        return 1 if progress.failures else 0
    except KeyboardInterrupt:
        progress.update("Interrupted", detail="Repeat the command to resume.")
        return 130


def check_machine(testing):
    import numpy, scipy, matplotlib, pandas, sklearn, torch, torchvision
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the environment before starting long training runs.")
    x = torch.ones((64,64), device="cuda")
    if (x @ x)[0,0].item() != 64:
        raise RuntimeError("The GPU computation check failed.")
    for script in ("training/run_mnist.py", "training/evaluate_original.py", "training/vendor/exp_static_corruptions.py",
                   "training/vendor/exp_fgsm.py", "training/vendor/exp_context_switching.py",
                   "statistics/import_upstream.py"):
        if not (testing / script).is_file():
            raise FileNotFoundError(testing / script)
    return dict(host=platform.node(), python=platform.python_version(), torch=str(torch.__version__),
                torchvision=torchvision.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                numpy=numpy.__version__, scipy=scipy.__version__, pandas=pandas.__version__,
                matplotlib=matplotlib.__version__, sklearn=sklearn.__version__)


def select_implementation(args):
    """Optimized only where a validation receipt matches this environment and sources."""
    if __package__:
        from .validation import resolve
    else:
        from validation import resolve
    resolution = resolve(original=args.original, testing=args.testing)
    if resolution["implementation"] == "optimized":
        if __package__:
            from .worker import verify_runtime
        else:
            from worker import verify_runtime
        verify_runtime()
    return resolution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--testing", type=Path, default=EXPERIMENTS_DIR / "testing")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--input", type=Path, help="Import verified standalone tasks without retraining")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(PANEL))
    parser.add_argument("--plan", action="store_true", help="Preview the queue without starting training")
    parser.add_argument("--check", action="store_true", help="Check the CUDA environment without training")
    parser.add_argument("--ablations", action="store_true", help="Run the four intermediate MNIST variants")
    parser.add_argument("--original", action="store_true",
                        help="Run the original 2db791e scripts even in a validated environment")
    parser.add_argument("--variants", nargs="+", choices=ABLATIONS, help="Subset of --ablations, in queue order")
    args = parser.parse_args()
    if not args.seeds or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide distinct, nonnegative seeds.")
    if args.variants and (not args.ablations or len(set(args.variants)) != len(args.variants)):
        parser.error("--variants requires --ablations and distinct variant names.")
    if args.input and not args.input.is_dir():
        parser.error(f"Missing standalone input: {args.input}")
    if args.plan:
        jobs = list(plan(args.seeds, args.ablations, args.variants))
        for stage in dict.fromkeys(job[0] for job in jobs):
            print(f"{TITLES[stage]}: {sum(job[0] == stage for job in jobs)} tasks")
        print(f"Total: {len(jobs)} tasks, seeds {args.seeds}")
        return 0
    out = (args.out or DEFAULT_OUTPUT).resolve()
    if args.ablations:
        out = out / 'ablations'
    out.mkdir(parents=True, exist_ok=True)
    with run_lock(out):
        try:
            machine = check_machine(args.testing)
            resolution = select_implementation(args)
        except (OSError, ImportError, RuntimeError, ValueError) as exc:
            total = len(list(plan(args.seeds, args.ablations, args.variants)))
            Progress(out, total).update("Preflight failed", detail=str(exc))
            raise
        optimized = resolution["implementation"] == "optimized"
        machine["mnist_worker"] = resolution["implementation"]
        if optimized:
            machine.update(mnist_validation=resolution["fingerprint"], optimized_sha256=resolution["optimized_sha256"])
        print(f"MNIST implementation: {resolution['implementation']} — {resolution['reason']}", flush=True)
        atomic_text(out / "environment.json", json.dumps(machine, ensure_ascii=False, indent=2))
        if args.check:
            message = (f"Astro-PC preflight | {now()}\nHost: {machine['host']}\nGPU: {machine['gpu']}\nCUDA: {machine['cuda']}\n"
                       f"MNIST implementation: {resolution['implementation']}\n")
            print(message)
            return 0
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            return run_tasks(args.testing.resolve(), out, args.seeds, args.ablations, args.variants,
                            optimized=optimized, reuse=args.input)
        finally:
            if os.name == "nt":
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    sys.exit(main())
