"""Validate the optimized MNIST implementation on this machine and record a receipt.

The optimized worker becomes the default only in an environment where this suite has
shown that it reproduces the pinned 2db791e vendor bit for bit. A receipt is tied to the
hardware, driver, libraries and the exact optimized and vendor sources. From the root:

    python -B -m reproduction.experiments.validation run      # unit, batch and stage comparisons
    python -B -m reproduction.experiments.validation status   # implementation selected here
    python -B -m reproduction.experiments.validation replay --queue QUEUE --tasks KEY ...

`replay` reruns accepted queue tasks with the optimized worker in a scratch directory and
compares every output with the accepted attempt. It never writes into the queue.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile

EXPERIMENTS_DIR = Path(__file__).resolve().parent
ROOT = EXPERIMENTS_DIR.parents[1]
TESTING = EXPERIMENTS_DIR / "testing"
VENDOR = TESTING / "training" / "vendor"
MANIFEST = TESTING / "statistics" / "replicate" / "upstream_sha256.json"
OPTIMIZED = tuple(EXPERIMENTS_DIR / name for name in (
    "optimized_pc.py", "worker.py", "switch_protocol.py", "extend_context_512.py",
))
RECEIPTS = ROOT / "results" / "validation" / "mnist"
SCHEMA = 1
SEVEN = ("pc_K0", "pc_memory_K2", "astro_gain_only", "astro_gain_state_coupling",
         "astro_gain_state_coupling_leakage", "full_astro_pc", "passive_astro_pc")
BATCH_STAGES = ("static50", "switch60000")
BATCHES = 12
TASK = re.compile(r"([a-z]+\d+)-seed(\d+)(?:-([a-zA-Z0-9_]+))?")
# Only these recorded fields may differ between two runs of the same protocol.
VOLATILE = {"status.json": ("elapsed_time_seconds", "updated_at"),
            "checkpoint_last.pt": ("elapsed_time_seconds", "saved_at"),
            "manifest.json": ("trained_dir",)}
ENVIRONMENT = ("python", "torch", "torchvision", "cuda", "numpy", "gpu")


def source_digest() -> str:
    digest = hashlib.sha256()
    for path in OPTIMIZED:
        digest.update(path.name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def cpu_model() -> str:
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if os.name == "nt":
        try:
            import winreg

            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
                return str(winreg.QueryValueEx(handle, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def cuda_driver() -> str:
    """Display driver version from nvidia-smi, else the CUDA driver API version."""
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=60)
        versions = sorted(set(result.stdout.split()))
        if result.returncode == 0 and versions:
            return ",".join(versions)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        import ctypes

        library = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        version = ctypes.c_int()
        if library.cuDriverGetVersion(ctypes.byref(version)) == 0:
            return f"cuda-api-{version.value}"
    except (OSError, AttributeError):
        pass
    return "unknown"


def fingerprint() -> dict:
    """Everything that may change floating-point results of either implementation."""
    import numpy
    import PIL
    import torch
    import torchvision

    fp: dict = dict(
        schema=SCHEMA, optimized_sha256=source_digest(),
        vendor_manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        python=platform.python_version(), system=platform.system(), machine=platform.machine(),
        cpu=cpu_model(), torch=str(torch.__version__), torchvision=torchvision.__version__,
        numpy=numpy.__version__, pillow=PIL.__version__, torch_cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), cuda_driver=None, gpu=None,
    )
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        fp.update(cuda_driver=cuda_driver(), gpu=dict(name=props.name, capability=[props.major, props.minor],
                                                      multiprocessors=props.multi_processor_count,
                                                      memory=props.total_memory))
    return fp


def fingerprint_id(fp: dict) -> str:
    return hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()[:16]


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _valid_fingerprint(fp: dict) -> bool:
    if type(fp.get("schema")) is not int or fp["schema"] != SCHEMA:
        return False
    for key in ("optimized_sha256", "vendor_manifest_sha256"):
        if not _text(fp.get(key)) or not re.fullmatch("[0-9a-f]{64}", fp[key]):
            return False
    if not all(_text(fp.get(k)) for k in ("python", "system", "machine", "cpu", "torch", "torchvision",
                                          "numpy", "pillow")):
        return False
    if not {"gpu", "torch_cuda", "cudnn", "cuda_driver"} <= fp.keys():
        return False
    if fp["cudnn"] is not None and (type(fp["cudnn"]) is not int or fp["cudnn"] <= 0):
        return False
    gpu = fp["gpu"]
    if gpu is None:
        return fp["cuda_driver"] is None and (fp["torch_cuda"] is None or _text(fp["torch_cuda"]))
    return (isinstance(gpu, dict) and _text(gpu.get("name")) and _text(fp["torch_cuda"])
            and _text(fp["cuda_driver"]) and fp["cuda_driver"] != "unknown"
            and isinstance(gpu.get("capability"), list) and len(gpu["capability"]) == 2
            and all(type(n) is int and n >= 0 for n in gpu["capability"])
            and all(type(gpu.get(k)) is int and gpu[k] > 0 for k in ("memory", "multiprocessors")))


def _batch_proof(rows: object, cuda: bool) -> bool:
    if not isinstance(rows, list) or len(rows) != len(SEVEN):
        return False
    # benchmark_mnist compares the 12 warmup updates as well as the measured batches.
    updates = 12 + BATCHES * (3 if cuda else 1)
    for row in rows:
        if (not isinstance(row, dict) or row.get("variant") not in SEVEN
                or row.get("passed", True) is not True or row.get("error") is not None
                or type(row.get("updates")) is not int or row["updates"] < updates
                or type(row.get("removals")) is not int or row["removals"] < 0):
            return False
    return len({row["variant"] for row in rows}) == len(SEVEN)


def _stage_proof(check: dict) -> bool:
    equivalent = check.get("equivalent")
    if not isinstance(equivalent, dict) or not all(_text(k) and _text(v) for k, v in equivalent.items()):
        return False
    if "identical" in check:
        paths = check["identical"]
        return (isinstance(paths, list) and bool(paths or equivalent) and all(map(_text, paths))
                and len(set(paths)) == len(paths) and not set(paths).intersection(equivalent))
    # A schema-1 receipt may record only file counts in the stage summary.
    summary = check.get("summary")
    match = isinstance(summary, str) and re.match(r"\((\d+) files: (\d+) identical, (\d+) equivalent;", summary)
    if not match:
        return False
    files, same, other = map(int, match.groups())
    return files > 0 and files == same + other and other == len(equivalent)


def _checks_passed(checks: object, level: str, cuda: bool) -> bool:
    device = "cuda" if cuda else "cpu"
    required = {f"batches-{stage}-{device}" for stage in BATCH_STAGES}
    required.add("unit-cpu")
    if cuda:
        required.add("unit-cuda")
    if level != "quick":
        required.update(("clean2000-cpu", "switch512-cpu"))
        if level == "full":
            required.add("clean60000-cpu")
        if cuda:
            required.update(("static-1-epoch-cuda", "fgsm-cuda", "switch-1024-cuda"))
    if not isinstance(checks, list) or len(checks) != len(required):
        return False
    for check in checks:
        if (not isinstance(check, dict) or check.get("passed") is not True or check.get("error") is not None
                or any(check.get(k) for k in ("missing", "extra", "mismatch"))):
            return False
        name = check.get("name")
        if not isinstance(name, str) or name not in required:
            return False
        required.remove(name)
        if name.startswith("batches-"):
            if not _batch_proof(check.get("variants"), cuda):
                return False
        else:
            unit = name.startswith("unit-")
            for key in ("seconds",) if unit else ("original_seconds", "optimized_seconds"):
                if type(check.get(key)) not in (int, float) or not 0 < check[key] < float("inf"):
                    return False
            if not unit and not _stage_proof(check):
                return False
    return True


def _complete_report(record: dict, identity: str) -> bool:
    fp = record.get("fingerprint")
    if (type(record.get("schema")) is not int or record["schema"] != SCHEMA
            or not isinstance(fp, dict) or not _valid_fingerprint(fp)
            or record.get("fingerprint_id") != identity or fingerprint_id(fp) != identity
            or type(record.get("seed")) is not int or record["seed"] < 0):
        return False
    try:
        created = datetime.fromisoformat(record["created"])
    except (KeyError, ValueError, TypeError):
        return False
    cuda = fp["gpu"] is not None
    return (created.tzinfo is not None and record.get("devices") == (["cpu", "cuda"] if cuda else ["cpu"])
            and _checks_passed(record.get("checks"), record["level"], cuda))


def _read_receipt(identity: object) -> dict:
    if not isinstance(identity, str) or not re.fullmatch("[0-9a-f]{16}", identity):
        raise ValueError("Invalid MNIST validation fingerprint ID")
    try:
        receipt = json.loads((RECEIPTS / f"{identity}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f"Missing or unreadable MNIST validation receipt: {identity}") from exc
    if (not isinstance(receipt, dict) or receipt.get("passed") is not True
            or receipt.get("level") not in ("standard", "full") or not _complete_report(receipt, identity)):
        raise ValueError(f"Invalid or incomplete MNIST validation receipt: {identity}")
    return receipt


def receipt_for(fp: dict) -> dict | None:
    try:
        receipt = _read_receipt(fingerprint_id(fp))
    except ValueError:
        return None
    return receipt if receipt["fingerprint"] == fp else None


def resolve(*, original: bool = False, testing: Path | None = None) -> dict:
    """Select the MNIST implementation: optimized only where a passing receipt matches."""
    if original:
        return dict(implementation="original", reason="requested (--original)")
    if testing is not None and Path(testing).resolve() != TESTING.resolve():
        return dict(implementation="original", reason="external --testing tree")
    try:
        fp = fingerprint()
    except Exception as exc:  # noqa: BLE001 - any failure means the environment is not certified
        return dict(implementation="original", reason=f"environment not inspectable ({exc})")
    identity = fingerprint_id(fp)
    receipt = receipt_for(fp)
    if receipt is None:
        return dict(implementation="original", fingerprint=identity,
                    reason=f"no validation receipt for this environment ({identity}); "
                           "run: python -m astropc validate")
    return dict(implementation="optimized", fingerprint=identity, optimized_sha256=fp["optimized_sha256"],
                reason=f"validated {receipt['created']} (receipt {identity})")


def environment_summary(fp: dict) -> dict:
    gpu = fp["gpu"]["name"] if fp.get("gpu") else None
    return dict(python=fp["python"], torch=fp["torch"], torchvision=fp["torchvision"],
                cuda=fp["torch_cuda"], numpy=fp["numpy"], gpu=gpu)


def verify_recorded_environment(env: dict) -> None:
    """Verify an optimized queue export against its local receipt, not this machine."""
    if not isinstance(env, dict) or env.get("mnist_worker") not in ("optimized", "fast-fp32"):
        raise ValueError("Missing optimized MNIST worker metadata")
    fp = _read_receipt(env.get("mnist_validation"))["fingerprint"]
    expected = dict(environment_summary(fp), optimized_sha256=fp["optimized_sha256"])
    for key, value in expected.items():
        if key not in env or env[key] != value:
            raise ValueError(f"{key} does not match the MNIST validation receipt")


# --------------------------------------------------------------------------- comparisons


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_bits():
    if str(VENDOR) not in sys.path:
        # Vendor checkpoints pickle flat module names (pc, controller, early_stopping).
        sys.path.append(str(VENDOR))
    from reproduction.experiments.optimized_pc import check_bits

    return check_bits


def _equivalent(name: str, reference: Path, candidate: Path) -> str:
    """Compare by value. Return the reason two different byte streams are equivalent."""
    check_bits = _check_bits()
    volatile = VOLATILE.get(name, ())
    if name.endswith(".pt"):
        import torch

        a = torch.load(reference, map_location="cpu", weights_only=False)
        b = torch.load(candidate, map_location="cpu", weights_only=False)
        if isinstance(a, dict) and isinstance(b, dict):
            for key in volatile:
                a.pop(key, None)
                b.pop(key, None)
        check_bits(a, b, name)
        return "values identical" + (f" except {', '.join(volatile)}" if volatile else "")
    if name.endswith(".npz"):
        import numpy as np

        with np.load(reference) as a, np.load(candidate) as b:
            if sorted(a.files) != sorted(b.files):
                raise ValueError("different arrays")
            for key in a.files:
                x, y = a[key], b[key]
                if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                    raise ValueError(f"array {key} differs")
        return "arrays identical (archive timestamps differ)"
    if name.endswith(".pkl"):
        import pickle

        check_bits(pickle.loads(reference.read_bytes()), pickle.loads(candidate.read_bytes()), name)
        return "values identical (pickle object sharing differs)"
    if name.endswith(".json") and volatile:
        a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (reference, candidate))
        for key in volatile:
            a.pop(key, None)
            b.pop(key, None)
        if a != b:
            raise ValueError("fields differ")
        return f"identical except {', '.join(volatile)}"
    raise ValueError("bytes differ")


def compare_tree(reference: Path, candidate: Path) -> dict:
    """Every file must be byte-identical or equivalent under the declared volatile fields."""
    ref = {p.relative_to(reference).as_posix() for p in reference.rglob("*") if p.is_file()}
    new = {p.relative_to(candidate).as_posix() for p in candidate.rglob("*") if p.is_file()}
    report: dict = dict(identical=[], equivalent={}, mismatch={}, missing=sorted(ref - new), extra=sorted(new - ref))
    if not ref and not new:
        report["mismatch"]["."] = "no output files to compare"
    for rel in sorted(ref & new):
        a, b = reference / rel, candidate / rel
        if a.stat().st_size == b.stat().st_size and _sha256(a) == _sha256(b):
            report["identical"].append(rel)
            continue
        try:
            report["equivalent"][rel] = _equivalent(a.name, a, b)
        except Exception as exc:  # noqa: BLE001 - every difference is reported, none is fatal here
            report["mismatch"][rel] = str(exc)
    report["passed"] = not (report["mismatch"] or report["missing"] or report["extra"])
    return report


def _tail(path: Path) -> str:
    lines = path.read_text(encoding="utf-8", errors="replace").strip().splitlines() if path.is_file() else []
    return lines[-1][-300:] if lines else ""


def run_stage(command: list, attempt: Path, *, optimized: bool) -> float:
    """Run one stage in its own interpreter exactly as the queue does; return wall seconds."""
    from reproduction.experiments import run_experiments as queue

    attempt.mkdir(parents=True)
    command = list(map(str, command))
    if optimized:
        if command[0] != str(queue.WORKER):
            raise ValueError("Expected an optimized worker command.")
        command.insert(1, "--unvalidated")
    log = attempt / "run.log"
    start = time.perf_counter()
    with log.open("wb") as stream:
        code = subprocess.run([sys.executable, "-u", *command], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                              env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}).returncode
    seconds = time.perf_counter() - start
    if code:
        raise RuntimeError(f"exit {code} in {attempt}: {_tail(log)}")
    return seconds


# --------------------------------------------------------------------------- validation suite


class Suite:
    def __init__(self, scratch: Path):
        self.scratch = scratch
        self.checks: list[dict] = []

    def record(self, name: str, passed: bool, **details) -> bool:
        self.checks.append(dict(name=name, passed=passed, **details))
        label = "OK  " if passed else "FAIL"
        info = details.get("summary") or details.get("error") or ""
        print(f"[{label}] {name} {info}".rstrip(), flush=True)
        return passed

    def unit(self, cuda: bool) -> bool:
        name = "unit-" + ("cuda" if cuda else "cpu")
        log = self.scratch / f"{name}.log"
        start = time.perf_counter()
        with log.open("wb") as stream:
            code = subprocess.run([sys.executable, "-B", str(ROOT / "tests" / "optimized_worker.py"),
                                   *(["--cuda"] if cuda else [])], cwd=ROOT, stdout=stream,
                                  stderr=subprocess.STDOUT).returncode
        seconds = round(time.perf_counter() - start, 1)
        return self.record(name, code == 0, seconds=seconds,
                           summary=f"({seconds} s)" if code == 0 else None,
                           error=None if code == 0 else _tail(log))

    def batches(self, device: str, stage: str, batches: int, repeats: int) -> bool:
        name = f"batches-{stage}-{device}"
        out = self.scratch / f"{name}.json"
        log = self.scratch / f"{name}.log"
        with log.open("wb") as stream:
            code = subprocess.run(
                [sys.executable, "-B", "-m", "reproduction.experiments.benchmark_mnist", "--device", device,
                 "--stage", stage, "--batches", str(batches), "--repeats", str(repeats),
                 "--variants", *SEVEN, "--json", str(out)],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT).returncode
        if code:
            return self.record(name, False, error=_tail(log))
        rows = json.loads(out.read_text(encoding="utf-8"))["variants"]
        updates = sum(r["updates"] for r in rows)
        removals = sum(r["removals"] for r in rows)
        return self.record(name, True, variants=rows,
                           summary=f"({updates} identical updates, {removals} removals, 7 variants)")

    def stage(self, name: str, build) -> Path | None:
        """Run original and optimized versions of one stage and compare every output."""
        folder = self.scratch / name
        try:
            reference = folder / "original"
            candidate = folder / "optimized"
            times = (run_stage(build(reference, False), reference, optimized=False),
                     run_stage(build(candidate, True), candidate, optimized=True))
            report = compare_tree(reference / "data", candidate / "data")
        except (OSError, RuntimeError, ValueError) as exc:
            self.record(name, False, error=str(exc))
            return None
        files = len(report["identical"]) + len(report["equivalent"])
        summary = (f"({files} files: {len(report['identical'])} identical, {len(report['equivalent'])} equivalent; "
                   f"{times[0]:.1f} s -> {times[1]:.1f} s, {times[0] / times[1]:.2f}x)")
        problems = {k: report[k] for k in ("mismatch", "missing", "extra") if report[k]}
        self.record(name, report["passed"], original_seconds=round(times[0], 2),
                    optimized_seconds=round(times[1], 2), identical=report["identical"], equivalent=report["equivalent"],
                    summary=summary if report["passed"] else None,
                    error=None if report["passed"] else json.dumps(problems)[:600])
        return reference / "data" if report["passed"] else None


def validate(args: argparse.Namespace) -> int:
    from astropc.datasets import prepare_mnist
    from reproduction.experiments import run_experiments as queue

    fp = fingerprint()
    identity = fingerprint_id(fp)
    # The CPU stages always run; a visible GPU must be validated as well, since the receipt covers it.
    cuda = fp["gpu"] is not None
    print(f"Environment {identity}: Python {fp['python']}, torch {fp['torch']}, "
          f"{fp['gpu']['name'] if cuda else 'no GPU'}, {fp['cpu']}", flush=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    target = RECEIPTS / f"{identity}.json"
    # Retire the old proof before starting, so even an interrupted revalidation fails closed.
    if not args.quick and target.is_file():
        target.rename(RECEIPTS / f"previous-{identity}-{stamp}.json")
    scratch = (args.scratch or ROOT / "results" / "validation" / "scratch") / f"{identity}-{stamp}"
    scratch.mkdir(parents=True)
    prepare_mnist(ROOT / "data" / "MNIST" / "raw")
    suite = Suite(scratch)
    seed = args.seed
    suite.unit(False)
    if cuda:
        suite.unit(True)
    device = "cuda" if cuda else "cpu"
    for stage in BATCH_STAGES:
        suite.batches(device, stage, BATCHES, 3 if cuda else 1)
    if not args.quick:
        def stage_command(stage, **extra):
            def build(attempt, optimized):
                command = queue.command(stage, seed, TESTING, attempt, extra.get("static"),
                                        models=extra.get("models"), optimized=optimized)
                for flag, value in extra.get("replace", {}).items():
                    command[command.index(flag) + 1] = value
                return [*command, *extra.get("append", ())]
            return build

        suite.stage("clean2000-cpu", stage_command("clean2000"))
        suite.stage("switch512-cpu", stage_command("switch512"))
        if args.full:
            suite.stage("clean60000-cpu", stage_command("clean60000"))
        if cuda:
            static = suite.stage("static-1-epoch-cuda", stage_command(
                "static50", models=("full_astro_pc",), replace={"--epochs": 1}))
            if static is not None:
                suite.stage("fgsm-cuda", stage_command("fgsm50", static=static, models=("full_astro_pc",)))
            else:
                suite.record("fgsm-cuda", False, error="requires the static comparison")
            suite.stage("switch-1024-cuda", stage_command(
                "switch60000", append=("--train_subset", 1024, "--test_subset", 1000)))
    level = "quick" if args.quick else "full" if args.full else "standard"
    record = dict(schema=SCHEMA, fingerprint=fp, fingerprint_id=identity, level=level,
                  created=datetime.now().astimezone().isoformat(timespec="seconds"),
                  devices=["cpu", "cuda"] if cuda else ["cpu"], seed=seed, checks=suite.checks)
    passed = record["passed"] = _complete_report(record, identity)
    if passed and not args.quick:
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        tmp.replace(target)
        print(f"Receipt: {target}")
    else:
        target = RECEIPTS / f"report-{identity}-{stamp}.json"
        target.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"{'Quick checks passed' if passed else 'Validation FAILED'}; no receipt written. Report: {target}")
    if passed and not args.keep:
        shutil.rmtree(scratch)
    elif not passed:
        print(f"Outputs kept for inspection: {scratch}")
    return 0 if passed else 1


# --------------------------------------------------------------------------- replay accepted tasks


def task_environment(queue_dir: Path, key: str) -> dict:
    archive = queue_dir / "archives" / f"{key}.zip"
    with ZipFile(archive) as bundle:
        if "environment.json" not in bundle.namelist():
            return {}
        return json.loads(bundle.read("environment.json").decode("utf-8-sig"))


def replay(args: argparse.Namespace) -> int:
    from astropc.datasets import prepare_mnist
    from reproduction.experiments import run_experiments as queue

    queue_dir = args.queue.resolve()
    if queue_dir.name != "ablations" and (queue_dir / "ablations" / "tasks").is_dir() and not (
            queue_dir / "tasks").is_dir():
        queue_dir = queue_dir / "ablations"
    keys = args.tasks or sorted(p.parent.name for p in (queue_dir / "tasks").glob("*/completed.json"))
    if args.seeds or args.stages:
        keys = [key for key in keys if (match := TASK.fullmatch(key))
                and (not args.seeds or int(match[2]) in args.seeds)
                and (not args.stages or match[1] in args.stages)]
    if not keys:
        raise SystemExit(f"No accepted tasks selected in {queue_dir}.")
    current = environment_summary(fingerprint())
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    scratch = (args.scratch or ROOT / "results" / "validation" / "replay") / stamp
    scratch.mkdir(parents=True)
    report: dict = dict(queue=str(queue_dir), environment=current, created=stamp, tasks={})
    failures = 0
    prepared = False
    for key in keys:
        match = TASK.fullmatch(key)
        entry = report["tasks"].setdefault(key, {})
        if not match or match[1] not in queue.TITLES or match[1] == "frozen50":
            entry.update(status="skipped", reason="not a replayable training or FGSM task")
            print(f"[SKIP] {key}: {entry['reason']}", flush=True)
            continue
        stage, seed, variant = match[1], int(match[2]), match[3]
        try:
            accepted = queue.accepted_attempt(queue_dir, key)
            if accepted is None:
                raise ValueError("no accepted attempt (completed.json)")
            recorded = task_environment(queue_dir, key)
            if not isinstance(recorded, dict):
                raise ValueError("invalid environment.json")
            entry.update(reference=str(accepted), reference_environment=recorded,
                         reference_implementation=recorded.get("mnist_worker") or "unknown")
            differences = [k for k in ENVIRONMENT if k not in recorded or recorded[k] != current[k]]
            if differences and not args.force_environment:
                entry.update(status="skipped", reason="different environment: " + ", ".join(differences))
                print(f"[SKIP] {key}: {entry['reason']}", flush=True)
                continue
            static = None
            if stage == "fgsm50":
                static = queue.accepted_attempt(queue_dir, queue.key("static50", seed, variant))
                if static is None:
                    raise ValueError("the matching static50 task is not accepted")
                static = static / "data"
            attempt = scratch / key
            command = queue.command(stage, seed, TESTING, attempt, static, variant, optimized=True)
            if not prepared:
                prepare_mnist(ROOT / "data" / "MNIST" / "raw")
                prepared = True
            seconds = run_stage(command, attempt, optimized=True)
            comparison = compare_tree(accepted / "data", attempt / "data")
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            failures += 1
            entry.update(status="error", reason=str(exc))
            print(f"[FAIL] {key}: {exc}", flush=True)
            continue
        recorded_seconds = sorted(
            json.loads(p.read_text(encoding="utf-8")).get("elapsed_time_seconds", 0.0)
            for p in (accepted / "data" / "runs").glob("*/status.json")) if stage == "static50" else []
        entry.update(status="identical" if comparison["passed"] else "different", optimized_seconds=round(seconds, 1),
                     reference_training_seconds=recorded_seconds, **comparison)
        files = len(comparison["identical"]) + len(comparison["equivalent"])
        if comparison["passed"]:
            print(f"[OK  ] {key}: {files} files ({len(comparison['identical'])} byte-identical, "
                  f"{len(comparison['equivalent'])} equivalent) in {seconds:.1f} s", flush=True)
            for rel, reason in comparison["equivalent"].items():
                print(f"         {rel}: {reason}", flush=True)
            if not args.keep:
                shutil.rmtree(attempt / "data")
        else:
            failures += 1
            problems = {k: comparison[k] for k in ("mismatch", "missing", "extra") if comparison[k]}
            print(f"[FAIL] {key}: {json.dumps(problems)[:800]}", flush=True)
        (scratch / "replay-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (scratch / "replay-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    compared = sum(entry.get("status") in ("identical", "different") for entry in report["tasks"].values())
    print(f"Replay: {compared} compared, {failures} failed. Report: {scratch / 'replay-report.json'}")
    return int(bool(failures) or not compared)


# --------------------------------------------------------------------------- command line


def parse_seeds(text: str) -> list[int]:
    seeds = []
    for part in text.replace(" ", ",").split(","):
        if part:
            first, _, last = part.partition("-")
            seeds.extend(range(int(first), int(last or first) + 1))
    return seeds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    status = sub.add_parser("status", help="Show the MNIST implementation selected in this environment")
    status.add_argument("--json", action="store_true")
    run = sub.add_parser("run", help="Run the validation suite; write a receipt if every check passes")
    run.add_argument("--quick", action="store_true", help="Unit and batch checks only; no receipt")
    run.add_argument("--full", action="store_true", help="Also compare the one-epoch 60,000-image CPU fit")
    run.add_argument("--seed", type=int, default=5)
    run.add_argument("--scratch", type=Path, help="Parent of the temporary comparison directory")
    run.add_argument("--keep", action="store_true", help="Keep the compared outputs after success")
    rep = sub.add_parser("replay", help="Rerun accepted queue tasks and compare with their outputs")
    rep.add_argument("--queue", type=Path, required=True, help="Queue folder (with tasks/ and archives/)")
    rep.add_argument("--tasks", nargs="+", help="Task IDs; default: every accepted task")
    rep.add_argument("--seeds", type=parse_seeds)
    rep.add_argument("--stages", type=lambda s: s.split(","))
    rep.add_argument("--scratch", type=Path, help="Parent of the replay directory")
    rep.add_argument("--keep", action="store_true", help="Keep replayed outputs after a match")
    rep.add_argument("--force-environment", action="store_true",
                     help="Compare even when the recorded environment differs (expect differences)")
    args = parser.parse_args(argv)
    if args.action == "status":
        resolution = resolve()
        print(json.dumps(resolution) if args.json else
              f"MNIST implementation: {resolution['implementation']} — {resolution['reason']}")
        return 0
    if args.action == "run":
        if args.quick and args.full:
            parser.error("--quick and --full are exclusive.")
        return validate(args)
    return replay(args)


if __name__ == "__main__":
    sys.exit(main())
