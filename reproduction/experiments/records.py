"""Scientific identities shared by the standalone stages and the MNIST queue."""

import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from zipfile import Path as ZipPath, ZipFile

if __package__:
    from .testing.statistics.replicate.replay import MD5, MODELS
    from .validation import verify_recorded_environment
    from .switch_protocol import COUPLING, check_noise_rule, small_protocol
else:
    from testing.statistics.replicate.replay import MD5, MODELS
    from validation import verify_recorded_environment
    from switch_protocol import COUPLING, check_noise_rule, small_protocol

TASK = re.compile(r"([a-z]+\d+)-seed(\d+)(?:-([a-zA-Z0-9_]+))?")
TESTING = Path(__file__).resolve().parent / "testing"
CONTEXTS = ("clean", "gaussian_noise", "motion_blur", "pixelation", "brightness")


def read_record(path: Path | ZipPath) -> dict:
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(record, dict):
        raise ValueError(f"Invalid object: {path.name}")
    return record


def require(record: dict, **expected) -> None:
    if not isinstance(record, dict):
        raise ValueError("Invalid scientific record: expected an object")
    for name, value in expected.items():
        if name not in record or record[name] != value:
            raise ValueError(f"{name}: expected {value!r}, got {record.get(name)!r}")


def recorded_worker(env: dict) -> str:
    worker = env.get("mnist_worker", "unknown")
    if worker in ("optimized", "fast-fp32"):
        verify_recorded_environment(env)
        return "optimized"
    if worker not in ("original", "unknown"):
        raise ValueError(f"Unknown mnist_worker: {worker!r}")
    return worker


def reference_config(model: str, stage: str) -> dict:
    """Expected pinned settings for inspection, never overrides for training."""
    if model not in MODELS:
        raise ValueError(f"Unknown MNIST variant: {model}")
    full = model in ("full_astro_pc", "passive_astro_pc")
    coupled = full or model in ("astro_gain_state_coupling", "astro_gain_state_coupling_leakage")
    return dict(
        dataset="mnist", method="pc", dtype="torch.float32", activation_function="tanh",
        hidden_dims=None, batch_size=64, early_stop_enabled=False,
        pc_infer_steps=50, pc_state_lr=0.025, pc_beta=3.0, pc_lr_weights=0.075,
        pc_weight_decay=0.0, pc_grad_clip=None, pc_frac_rho=0.85, pc_frac_normalize=True,
        pc_frac_memory_len=0 if model == "pc_K0" else 2,
        astro_controller_enabled=model not in ("pc_K0", "pc_memory_K2"),
        astro_controller_update_period_steps=100, astro_controller_warmup_steps=0,
        astro_controller_dynamics="passive_slow_gain" if model == "passive_astro_pc" else "astro_state",
        astro_controller_gain_scale=0.25, astro_controller_state_smoothing=0.25,
        astro_controller_passive_state_drive=0.5, astro_controller_state_coupling_enabled=coupled,
        astro_controller_state_coupling_strength=COUPLING,
        astro_controller_state_coupling_radius=1, astro_controller_leak_radius=1,
        astro_controller_leak_enabled=full or model == "astro_gain_state_coupling_leakage",
        astro_controller_leak_baseline=None, phago_enabled=full,
        phago_hard_patience=2, phago_max_prune_fraction=0.01,
    )


def check_config(record: dict, model: str, stage: str) -> None:
    require(record, **reference_config(model, stage))
    if record.get("pc_log_drift_drives"):
        raise ValueError("Unexpected drift logging")


def check_clean(protocol: Path | ZipPath, stage: str, seed: int, device: str) -> None:
    reference = "results" if stage == "clean2000" else "results_full_fgsm"
    expected = read_record(TESTING / "training" / reference / "protocol.json")
    expected.update(seeds=[seed], device=device, fgsm=None if stage == "clean2000" else 0.05)
    actual = read_record(protocol)
    for key, value in expected.items():
        if key not in ("torch", "numpy", "download") and (key not in actual or actual[key] != value):
            raise ValueError(f"Incompatible {stage} {key}: {protocol.name}")


def check_design(path: Path | ZipPath, stage: str, seed: int, models: tuple[str, ...]) -> None:
    manifest = read_record(path)
    if stage == "switch512":
        expected = small_protocol()
        if tuple(models) != ("pc_K0", "full_astro_pc", "passive_astro_pc") or "variants" in manifest:
            expected["variants"] = list(models)
        require(manifest, device="cpu", **expected)
        return
    require(manifest, seeds=[seed])
    if stage == "fgsm50":
        require(manifest, variants=list(models), epsilons_raw_pixel_units=[i / 100 for i in range(6)])
        return
    base = manifest["base_config"]
    check_config(base, "full_astro_pc", "static50")
    corruption = dict(gaussian_std=0.275, brightness_delta=0.25, motion_kernel=11, pixel_size=5)
    if stage == "static50":
        require(base, epochs=50)
        require(manifest, variants=list(models), corruption_parameters=dict(corruption, corruption_seed=12345))
        if sorted(manifest["corruptions"]) != sorted(CONTEXTS):
            raise ValueError("Invalid static50 corruptions")
        return
    require(base, seed=seed)
    require(manifest, selected_variants=list(models), context_dim=5, context_task="corruption",
            contexts=list(CONTEXTS), cycles=3, schedule=list(CONTEXTS) * 3, block_epochs=2,
            batch_size=64, context_scale=1, train_subset=None, test_subset=None,
            corruption_parameters=corruption)
    if [spec["name"] for spec in manifest["variants"]] != list(models):
        raise ValueError("Invalid switch60000 variants")
    for spec in manifest["variants"]:
        cfg = {**base, **spec["overrides"]}
        check_config(cfg, spec["name"], stage)
    check_noise_rule(manifest)


def check_history(rows: list[dict], cfg: dict, name: str) -> None:
    for row in rows:
        require(row, failed="0", imputed_after_failure="0", method="pc", dataset="mnist",
                astro_controller_dynamics=cfg["astro_controller_dynamics"])
        for key in ("pc_frac_memory_len", "pc_frac_rho", "astro_controller_update_period_steps",
                    "astro_controller_state_coupling_strength"):
            if float(row[key]) != cfg[key]:
                raise ValueError(f"{name} epoch {row['epoch']}: {key}")
        for key in ("astro_controller_enabled", "astro_controller_state_coupling_enabled",
                    "astro_controller_leak_enabled", "phago_enabled"):
            if row[key] not in (str(cfg[key]), str(int(cfg[key]))):
                raise ValueError(f"{name} epoch {row['epoch']}: {key}")


def static_run(run: Path | ZipPath, seed: int, model: str) -> dict:
    cfg = read_record(run / "config.json")
    require(cfg, seed=seed, epochs=50)
    check_config(cfg, model, "static50")
    status = read_record(run / "status.json")
    require(status, run_name=run.name, seed=seed, status="completed", last_completed_epoch=50)
    if not 0 < float(status["elapsed_time_seconds"]) < math.inf:
        raise ValueError(f"Invalid elapsed time: {run.name}")
    return cfg


def resume_epoch(run: Path, seed: int, model: str, workers: int) -> int:
    """Inspect metadata before the vendor can overwrite config.json or skip a terminal run."""
    cfg = read_record(run / "config.json")
    require(cfg, seed=seed, epochs=50, num_workers=workers, mnist_root="./data")
    check_config(cfg, model, "static50")
    status = read_record(run / "status.json")
    require(status, run_name=run.name, seed=seed)
    epoch = status["last_completed_epoch"]
    if (type(epoch) is not int or not 0 <= epoch <= 50
            or status["status"] not in ("running", "interrupted", "failed", "completed")
            or status["status"] == "completed" and epoch != 50):
        raise ValueError(f"Invalid status or epoch in {run}")
    checkpoint = run / "checkpoints" / "checkpoint_last.pt"
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise ValueError(f"Missing or empty checkpoint: {checkpoint}")
    return epoch


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_inputs(data: Path, seed: int) -> dict:
    files = [data / "protocol.json", data / "metrics.csv",
             *(data / "weights" / f"{m}-seed{seed}.pt" for m in ("PC", "Astro-PC"))]
    for path in files:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty M02 artefact: {path}")
    return {p.name: digest(p) for p in files}


def verify_inputs(data: Path, inputs: dict) -> None:
    path = data.parent / "training.json"
    if not path.exists():
        return
    recorded = read_record(path)
    if "runs" in inputs:
        recorded["runs"] = {name: recorded["runs"][name] for name in inputs["runs"]}
    if recorded != inputs:
        raise ValueError(f"Training inputs no longer match {path}")


def training_inputs(static: Path, seed: int, models: tuple[str, ...]) -> dict:
    """Hash the entire checkpoint, including biases, pruning masks and PC state."""
    inputs = {}
    for model in models:
        run = static / "runs" / f"{model}__seed{seed}"
        cfg = static_run(run, seed, model)
        if "mnist_root" in cfg and Path(cfg["mnist_root"]) != Path("data"):
            raise ValueError(f"Unexpected MNIST root: {run}")
        checkpoint = run / "checkpoints" / "checkpoint_last.pt"
        if not checkpoint.stat().st_size:
            raise ValueError(f"Empty checkpoint: {checkpoint}")
        inputs[model] = dict(config=digest(run / "config.json"), checkpoint=digest(checkpoint),
                             epochs=digest(run / "metrics.csv"))
    return dict(seed=seed, epoch=50, mnist=MD5, runs=inputs,
                scores=digest(static / "corrupted_mnist_raw_results.csv"))


def check_clean_pair(static: Path, result: Path, stage: str, seed: int, models: tuple[str, ...]) -> None:
    """FGSM zero must use the clean checkpoint; frozen evaluation uses CPU reductions."""
    def rows(file):
        with file.open(encoding="utf-8-sig", newline="") as stream:
            return [r for r in csv.DictReader(stream) if r["seed"] == str(seed)]

    clean = rows(static / "corrupted_mnist_raw_results.csv")
    scores = rows(result)
    for model in models:
        baseline, = (r for r in clean if r["model_name"] == model and r["corruption"] == "clean")
        if stage == "fgsm50":
            zero, = (r for r in scores if r["model_name"] == model and float(r["epsilon"]) == 0)
            if any(float(zero[k]) != float(baseline[k]) for k in ("test_acc", "test_loss")):
                raise ValueError(f"{model}, seed {seed}: FGSM epsilon=0 differs from clean")
        else:
            test, = (r for r in scores if r["run"] == f"{model}__seed{seed}" and r["split"] == "test")
            if (float(test["accuracy"]) != float(baseline["test_acc"]) or
                    abs(float(test["frozen_ce"]) - float(baseline["test_loss"])) >= 1e-6):
                raise ValueError(f"{model}, seed {seed}: frozen50 differs from clean")


def check_archive(archive: ZipFile) -> None:
    names = archive.namelist()
    if "ambiente.json" in names:
        raise ValueError("Older task ZIP format. Use the version that created the queue to check it.")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate ZIP member")
    bad = archive.testzip()
    if bad is not None:
        raise ValueError(f"CRC failure: {bad}")


def receipt_attempt(folder: Path, key: str, archive: ZipFile) -> Path | None:
    path = folder / "tasks" / key / "completed.json"
    if not path.is_file():
        return None
    receipt = read_record(path)
    name = receipt.get("attempt")
    if not isinstance(name, str) or not re.fullmatch(r"attempt-[\w-]+", name):
        raise ValueError(f"Invalid receipt attempt: {key}")
    attempt = path.parent / name
    if not attempt.is_dir() or attempt.is_symlink() or attempt.resolve().parent != path.parent.resolve():
        raise ValueError(f"Invalid receipt attempt: {attempt}")
    if "archive_sha256" in receipt and digest(folder / "archives" / f"{key}.zip") != receipt["archive_sha256"]:
        raise ValueError(f"Receipt ZIP mismatch: {key}")
    for member in archive.namelist():
        if member == "environment.json" or member.endswith("/"):
            continue
        local = (attempt / member).resolve()
        if not local.is_relative_to(attempt.resolve()) or local.read_bytes() != archive.read(member):
            raise ValueError(f"Receipt content mismatch: {member}")
    return attempt
