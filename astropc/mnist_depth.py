"""Read-only planning and scientific checks for the clean MNIST depth study."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from uuid import uuid4

from reproduction.experiments import records, run_experiments as queue, validation
from reproduction.experiments.testing.statistics.replicate.replay import MD5, REF

from . import divergence
from .plans import Isolated, Plan
from .registry import MNIST_DEPTHS as DEPTHS, MNIST_DEPTH_SEEDS as SEEDS


MODELS = queue.PAIR
EPOCHS, BATCHES, BATCH_SIZE = 50, 938, 64
TRAIN_SIZE, TEST_SIZE = 60_000, 10_000
TRAINER = "reproduction.experiments.depth_mnist"
ANALYSIS = "astropc.analysis.mnist_depth"
PROTOCOL = dict(study="mnist-depth", schema=1, vendor=REF, mnist=MD5,
                train_size=TRAIN_SIZE, test_size=TEST_SIZE, batch_size=BATCH_SIZE,
                epochs=EPOCHS, batches=BATCHES, init="model.layers/fp32",
                order="static50-d4/torch-global/train-random-test/uint32-le/cumulative-sha256")

# CPU replay of the pinned MLP (including the aux-head draws) and both loader
# iterators: model.layers and SHA256 of ALL 50 concatenated cumulative hex hashes.
REFERENCE = {
    0: ("2a35e8115defd46b4cf1e77daeb76469e7c766dc84ac1b091355ad187ac098b2",
        "f1e0ed2b5315ceff686827e402590a59eee02800067e273ad21772419de6ad14"),
    1: ("71e5d469307892ce46c20d4f349c476b14f1b094089b6a3fb6dee361c973d373",
        "345b0382dd8374caac514a48d8edc583aac77d89bb876eedb3131cb2c8415617"),
    2: ("9173958601c3057f921d535667034325f9c93291dd73b27f285269bebc22b722",
        "eb1dc5fc4fff2cc368e77731da79c379065fd3b8408f8f0a3b34b1af6b41c2d0"),
    3: ("9ca3fc5d98feac6ccf1127a1e7f9b5bbf5489db6621e476f2a27b96a00e368f0",
        "d07bdad812295aa65724e6b5758cc9e13c9ed193a9d82b444bb8c1d0b3f03524"),
    4: ("d93ab7b797db634442adc7c049767b3965ea3c19e2341004fa2914a07e79747e",
        "a8b7d020705fa69107893be8dcb09ca24c2a41338f160c49260deecc625a0ca9"),
    5: ("cd6772e0679892671d039c90cb0cac1172e779a6f397bee838495a10fe773eca",
        "c8fb8f9b4917cf6e31d741c6e61683ef5e52764911fc6dd6011143d2c7c8cd04"),
    6: ("799134ebf0dc9a5eeb6170a2ff133f2e32b00252d97d77ac55a4e400444d3553",
        "a9a5703bc597289fe7da867f30b3052e4417dfddab97cb8ea526e5292159c52b"),
    7: ("56066ce0a9611a72b737f726504d9d0a53e9dfc9997007275532e8c241461ef7",
        "282ba42d7a6151d29c15a5ed71a63a076c2eeaae63a684ae1ebd1f20d5b781af"),
    8: ("cf6b80f1cdeef19d1fd3c9d3614672066a40f404e9b3b4845248aa4256099826",
        "980813e7f523e27924a8a65d373bfc0af5f8c3e05256549f37be26ce2bbf775b"),
    9: ("8c01eaf52986a62700ac609b5ce0ef9fb26c6f6df244af63d23dab2e4d33bb9f",
        "4a3c253cb26efb2ed0d4cd92bbbc456d7ab75e57635433034039899af746261c"),
    10: ("3a45e2d48ecbd0e54a8b15e296b702aa27d3d2c9b5c918927da81dfb8b6ea87f",
        "04bd98d2cbf29745f95ff967db02728e13bf667aabf689b6f2ae42995b7000e0"),
    11: ("03d26d0c487dac595464c6603babb6331eaa773e5364e0ad43609c0ce8831251",
        "f1d6c11dd5f7208e7d290707d70dfde16a9c2a2a457468402b1f3da0049eabd7"),
    12: ("6c8dcaca3505a75a1c591432d771fa72f5272dd393c7f6ee4a7994a896df0962",
        "b3ebfd44b507078a206f867c2313dabec1ae036d0daadcb34cf64c49d6b52091"),
    13: ("ec837689366975bc4b49faa80e3b18decd997c2e9886ae5233accb167af25fd0",
        "ab8ffdb2d1816a0cd9bf64fd46cd911c36d74df6113b3cc580649cfaa2eae524"),
    14: ("d4db83e0035d8b93ffc0ad78ffe4837186013d5914938ae9c085e7b70f9e55c2",
        "e2a6019102312de4c7763c6fee81c11f399d589c14db0f55285a27e50cd30d98"),
    15: ("74212c02ade956988b1e4570e31687d646322dce760f944907340310ded283a6",
        "4da3f3a185b21976adf878e8c2536e826cc96fae650b17d435826869f2ec5a5d"),
    16: ("87d08ac132d85ec7b3f9071def1d0190f7c5b686b29d19c170ce934fda257de8",
        "f4f6954ea3db0c1218385dc93e53f9e76b38c10dc27bac698299edd5782970f6"),
    17: ("63dcdb64f0c8d916a95a11aa97c9d81431717a3f490ac1b5f31a5f29a6199be8",
        "65fd9c5e76db66d917e8bc077c0c23e88e6d9ed78a0479ab0979ddf591cc101f"),
    18: ("a6e9721d46739d8859c87a222023762a2855a502364f82ec5ff920ddeca1180e",
        "1e01cb0460b38f093add5b4cbfd98f6b8976e787c3277603fceadc2c347cce17"),
    19: ("fb7f27d92af46d70e832c7c6ae5eb75ea433e871c92b6a52c0633eccde80354d",
        "9a5b72592af07ad54232bdb4baeb689317fcd85edaa7c56488bb9ba15d62d60a"),
    20: ("be45057330328c37c9c99c6818ef9f9d80b95d1018608f25bcb6d851d296b163",
        "e1f66993d8cae91f414afcc2d9d849785efe5b9dd0d34a978dc170fbdedf9af3"),
    21: ("85131b46ab9b08e8e19d1d1f025920bfe154fbfdd177cd41b4c9ccd94fb13e4e",
        "d2313e0fe506832d1dde53693ce72e396ec32dd83efa9c420b2c305546287854"),
    22: ("fe5c0bf08ab44e645f5c2a53e3c84ad5747a369c69a134cf2968ed5b29984b37",
        "f53aa59b10724aeb56f3baf136890aedf8da3fe92cd379d24e90f4608370590f"),
    23: ("4f0e7788eef7a5f49636e0fb51a468c826ce4d6f7ab30a01ff79f61fa54ece30",
        "abe3f4b654a5ed650552afbe8dc93d5eb6be1ee15b6269f2f9c20d27fbf85d14"),
    24: ("2c20a39b084ffff6d4e5af5fb18cd91aec84b362c26d81d7919c6df05793bc83",
        "13534935baa56084246a1dc830c49dcce35db16aefe04441716b5a829d8d6f8b"),
}


@dataclass(frozen=True)
class Run:
    depth: int
    seed: int
    model: str

    @property
    def key(self) -> str:
        return f"d{self.depth}-seed{self.seed:02}-{self.model}"

    @property
    def hidden(self) -> tuple[int, ...]:
        return (256,) * (self.depth - 1) + (128,)

    def folder(self, out: Path) -> Path:
        return out / "runs" / self.key


def grid(depths, seeds, models) -> tuple[Run, ...]:
    jobs = tuple(Run(*key) for key in product(depths, seeds, models))
    if not jobs or len(jobs) != len(set(jobs)) or any(
            j.depth not in DEPTHS or j.seed < 0 or j.model not in MODELS for j in jobs):
        raise ValueError("Empty, duplicate or invalid MNIST depth selection.")
    return jobs


def fingerprint(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def trainer_digest() -> str:
    script = queue.EXPERIMENTS_DIR / "depth_mnist.py"
    return sha256(script.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_json(path: Path, value) -> None:
    queue.atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def check_root(out: Path) -> None:
    marker = out / "mnist-depth.json"
    if marker.exists():
        if records.read_record(marker) != PROTOCOL or (out / "runs").is_symlink():
            raise ValueError(f"Incompatible MNIST protocol in {out}.")
    elif queue.has_outputs(out):
        raise ValueError(f"Not an MNIST depth directory: {out}. Choose a new --output directory.")


@contextmanager
def study_lock(out: Path):
    check_root(out)
    out.mkdir(parents=True, exist_ok=True)
    with queue.run_lock(out):
        check_root(out)
        marker = out / "mnist-depth.json"
        if not marker.exists():
            write_json(marker, PROTOCOL)
        yield


def check_config(job: Run, cfg: dict) -> None:
    expected = records.reference_config(job.model, "static50")
    expected.update(seed=job.seed, epochs=EPOCHS, pin_memory=False,
                    hidden_dims=None if job.depth == 4 else list(job.hidden))
    records.require(cfg, **expected)
    if (cfg.get("pc_log_drift_drives") or cfg["device"] not in ("cpu", "cuda")
            or type(cfg["num_workers"]) is not int or cfg["num_workers"] < 0):
        raise ValueError(f"{job.key}: incompatible configuration")


def read_metrics(folder: Path, job: Run, epochs: int | None = None) -> list[dict]:
    """All epochs of a result, or only the valid prefix kept by a terminal divergence."""
    if epochs is None:
        rows = queue.static_epochs(folder, job.seed)
    elif epochs:
        rows = queue.checked_csv(folder / "metrics.csv", job.seed, ("epoch",),
                                 {(str(i),) for i in range(1, epochs + 1)},
                                 ("train_loss", "test_loss", "train_acc", "test_acc", "epoch_mean_dW_rms"))
    elif (folder / "metrics.csv").exists():
        raise ValueError(f"{job.key}: metrics recorded without a valid epoch")
    else:
        return []
    cfg = records.reference_config(job.model, "static50")
    flags = ("astro_controller_state_coupling_enabled", "astro_controller_leak_enabled", "phago_enabled")
    keys = ("pc_frac_memory_len", "pc_frac_rho", "astro_controller_enabled", "astro_controller_update_period_steps",
            "astro_controller_dynamics", "astro_controller_state_coupling_strength")
    expected = {k: str(cfg[k]) for k in keys}
    expected.update({k: str(int(cfg[k])) for k in flags})
    for i, row in enumerate(rows, 1):
        records.require(row, epoch=str(i), method="pc", dataset="mnist", failed="0",
                        imputed_after_failure="0", failure_reason="", **expected)
    return rows


def check_trajectory(job: Run, initial: str, orders: list[str], *, complete: bool) -> None:
    if not isinstance(orders, list) or not 1 <= len(orders) <= EPOCHS or (complete and len(orders) != EPOCHS):
        raise ValueError(f"{job.key}: invalid epoch count")
    if (not all(isinstance(x, str) and re.fullmatch("[a-f0-9]{64}", x) for x in (initial, *orders))
            or len(set(orders)) != len(orders)):
        raise ValueError(f"{job.key}: invalid initialization or sample order digest")
    if job.seed in REFERENCE:
        expected_init, expected_orders = REFERENCE[job.seed]
        if job.depth == 4 and initial != expected_init:
            raise ValueError(f"{job.key}: initialization differs from static50")
        if len(orders) == EPOCHS and sha256("".join(orders).encode()).hexdigest() != expected_orders:
            raise ValueError(f"{job.key}: sample order differs from static50 at depth 4")


IDENTITY = ("key", "protocol", "config_sha256", "init_sha256", "hardware", "environment", "engine", "receipt",
            "script_sha256", "source")


def identity(job: Run, cfg: dict, initial: str, hardware: dict, engine: str, script: str) -> dict:
    return dict(key=job.key, protocol=PROTOCOL, config_sha256=fingerprint(cfg), init_sha256=initial,
                hardware=hardware, environment=validation.fingerprint_id(hardware), engine=engine,
                receipt=validation.receipt_for(hardware) if engine == "optimized" else None,
                script_sha256=script, source="depth")


def check_identity(job: Run, cfg: dict, info: dict) -> None:
    check_config(job, cfg)
    fp, engine, receipt = info["hardware"], info["engine"], info["receipt"]
    if not isinstance(fp, dict) or not validation._valid_fingerprint(fp):
        raise ValueError(f"{job.key}: incomplete environment record")
    env = validation.fingerprint_id(fp)
    records.require(info, key=job.key, protocol=PROTOCOL, config_sha256=fingerprint(cfg), environment=env,
                    source="depth", script_sha256=trainer_digest())
    records.require(fp, vendor_manifest_sha256=records.digest(validation.MANIFEST))
    if cfg["device"] == "cuda" and not fp["gpu"]:
        raise ValueError(f"{job.key}: missing CUDA provenance")
    if engine == "optimized":
        # Check the training environment independently of the reporting machine.
        if (not isinstance(receipt, dict) or receipt.get("fingerprint") != fp
                or receipt.get("passed") is not True or receipt.get("level") not in ("standard", "full")
                or not validation._complete_report(receipt, env)
                or fp["optimized_sha256"] != validation.source_digest()):
            raise ValueError(f"{job.key}: missing or incompatible validation receipt for the optimized worker")
    elif engine != "original" or receipt is not None:
        raise ValueError(f"{job.key}: unknown training implementation")


def check_progress(job: Run, info: dict, *, complete: bool) -> None:
    orders = info["orders"]
    check_trajectory(job, info["init_sha256"], orders, complete=complete)
    records.require(info, epochs=len(orders), updates=len(orders) * BATCHES, order_sha256=orders[-1])


@dataclass
class Curve:
    config: dict
    proof: dict
    rows: list[dict]


def read_curve(folder: Path, job: Run) -> Curve:
    info = records.read_record(folder / "result.json")
    cfg = records.read_record(folder / "config.json")
    check_identity(job, cfg, info)
    check_progress(job, info, complete=True)
    rows = read_metrics(folder, job)
    records.require(info, metrics_sha256=fingerprint(rows), finished=True)
    if not re.fullmatch("[a-f0-9]{64}", info["checkpoint_sha256"]):
        raise ValueError(f"{job.key}: invalid checkpoint digest")
    records.require(records.read_record(folder / "status.json"), run_name=job.key,
                    seed=job.seed, method="pc", dataset="mnist", status="completed",
                    last_completed_epoch=EPOCHS, stop_reason="max_epochs_reached")
    return Curve(cfg, info, rows)


def checkpoint(folder: Path) -> Path:
    return folder / "checkpoints" / "checkpoint_last.pt"


class DamagedCheckpoint(ValueError):
    """Missing or damaged data in an unfinished fit, distinct from an incompatible design."""


def checkpoint_record(path: Path, *fields: str) -> dict:
    if path.is_symlink():
        raise ValueError(f"External checkpoint metadata: {path.name}")
    try:
        record = json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DamagedCheckpoint(f"{path.name}: {exc}") from exc
    if not isinstance(record, dict) or not record or any(key not in record for key in fields):
        raise DamagedCheckpoint(f"Incomplete checkpoint metadata in {path.name}")
    return record


def read_proof(folder: Path, job: Run, cfg: dict, *, original: bool = False) -> dict:
    info = checkpoint_record(folder / "checkpoint.json", "checkpoint_sha256", "finished", "epochs", "orders")
    check_identity(job, cfg, info)
    check_progress(job, info, complete=False)
    if original:
        records.require(info, engine="original")
    if type(info["finished"]) is not bool or (info["finished"] and info["epochs"] != EPOCHS):
        raise ValueError(f"{job.key}: invalid or premature completion flag in checkpoint")
    path = checkpoint(folder)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"{job.key}: external checkpoint")
    if not path.stat().st_size or info["checkpoint_sha256"] != records.digest(path):
        raise DamagedCheckpoint(f"{path.name}: empty file or SHA-256 mismatch")
    return info


def read_status(folder: Path, job: Run) -> dict:
    status = checkpoint_record(folder / "status.json", "status", "last_completed_epoch")
    records.require(status, run_name=job.key, seed=job.seed, method="pc", dataset="mnist")
    return status


def read_checkpoint(folder: Path, job: Run, *, cfg: dict | None = None, original: bool = False) -> dict:
    if cfg is None:
        cfg = checkpoint_record(folder / "config.json")
    info = read_proof(folder, job, cfg, original=original)
    status = read_status(folder, job)
    if (status["status"] not in ("running", "interrupted", "failed", "completed")
            or (status["status"] == "completed" and not info["finished"])
            or not 0 <= status["last_completed_epoch"] <= info["epochs"]):
        raise ValueError(f"{job.key}: run status is inconsistent with the checkpoint")
    return info


def read_divergence(folder: Path, job: Run) -> Curve:
    """Terminal numerical failure: valid prefix and last valid checkpoint, never a result."""
    record = records.read_record(folder / divergence.RECORD)
    cfg = records.read_record(folder / "config.json")
    check_identity(job, cfg, record)
    divergence.check_record(record, epochs=EPOCHS, batches=BATCHES)
    records.require(record, model=job.model, seed=job.seed, depth=job.depth, hidden=list(job.hidden),
                    device=cfg["device"])
    epoch, last, orders = record["epoch"], record["last_valid_epoch"], record["orders"]
    check_trajectory(job, record["init_sha256"], orders, complete=False)
    if len(orders) != epoch:
        raise ValueError(f"{job.key}: sample orders do not match the divergence epoch")
    rows = read_metrics(folder, job, last)
    records.require(record, metrics_sha256=fingerprint(rows))
    if last:
        proof = read_proof(folder, job, cfg)
        records.require(proof, epochs=last, finished=False, orders=orders[:last],
                        **{key: record[key] for key in IDENTITY})
        records.require(record, checkpoint=dict(epochs=last, sha256=proof["checkpoint_sha256"]))
    elif checkpoint(folder).exists() or (folder / "checkpoint.json").exists():
        raise ValueError(f"{job.key}: checkpoint without a valid epoch")
    else:
        records.require(record, checkpoint=None)
    status = read_status(folder, job)
    # The trainer writes the record before the status; "failed" means it stopped in between.
    if status["status"] not in ("failed", divergence.STATUS) or status["last_completed_epoch"] != last:
        raise ValueError(f"{job.key}: run status is inconsistent with the divergence record")
    return Curve(cfg, record, rows)


def recorded(folder: Path, job: Run, stale: dict | None) -> dict:
    """New record left by a trainer that exits with divergence.EXIT_CODE."""
    record = read_divergence(folder, job).proof
    if record == stale:
        raise ValueError(f"{job.key}: divergence exit code without a new record")
    return record


def check_pairs(curves: dict[Run, Curve]) -> None:
    by_seed, by_pair = {}, {}
    for job, curve in curves.items():
        proof = curve.proof
        # A recoverable checkpoint provides a prefix, not a complete trajectory.
        current = proof["orders"]
        longest = by_seed.get(job.seed, [])
        n = min(len(current), len(longest))
        if current[:n] != longest[:n]:
            raise ValueError(f"Sample order differs across models or depths for seed {job.seed}")
        if len(current) > len(longest):
            by_seed[job.seed] = current
        signature = (proof["init_sha256"], proof["environment"], proof["engine"], curve.config["device"])
        if by_pair.setdefault((job.depth, job.seed), signature) != signature:
            raise ValueError(f"{job.key}: initialization, environment, engine or device differs within the pair")


@dataclass
class Selection:
    curves: dict[Run, Curve] = field(default_factory=dict)
    resumes: dict[Run, dict] = field(default_factory=dict)
    restarts: set[Run] = field(default_factory=set)
    damaged: dict[Run, str] = field(default_factory=dict)
    diverged: dict[Run, Curve] = field(default_factory=dict)
    interrupted: set[Run] = field(default_factory=set)
    errors: list[str] = field(default_factory=list)


def inspect(out: Path, jobs: tuple[Run, ...], args: argparse.Namespace) -> Selection:
    selection = Selection()
    check_root(out)
    partial = {}
    for job in jobs:
        folder = job.folder(out)
        try:
            if folder.is_symlink():
                raise ValueError("external training directory")
            if (folder / "result.json").exists():
                selection.curves[job] = read_curve(folder, job)
            elif (folder / divergence.RECORD).exists():
                selection.diverged[job] = partial[job] = read_divergence(folder, job)
            elif folder.exists():
                selection.interrupted.add(job)
                if not (args.report or args.resume):
                    raise ValueError("incomplete run. Use run depth --resume or choose a new --output.")
                if args.report:
                    continue  # excluded from the report, without reading its checkpoint
                path = checkpoint(folder)
                if path.is_symlink() or path.parent.is_symlink():
                    raise ValueError("External checkpoint")
                if not path.exists():
                    selection.restarts.add(job)
                    continue
                try:
                    cfg = checkpoint_record(folder / "config.json")
                    check_config(job, cfg)
                    if ((args.device and cfg["device"] != args.device)
                            or (args.workers is not None and cfg["num_workers"] != args.workers)):
                        raise ValueError("device or worker count differs from the checkpoint")
                    proof = read_checkpoint(folder, job, cfg=cfg, original=args.original)
                except DamagedCheckpoint as exc:
                    selection.damaged[job] = str(exc)
                    selection.restarts.add(job)
                    continue
                selection.resumes[job] = proof
                partial[job] = Curve(cfg, proof, [])
        except (ValueError, TypeError, KeyError, OSError, AttributeError) as exc:
            selection.errors.append(f"{job.key}: {exc}")
    check_pairs({**selection.curves, **partial})
    return selection


def preserve_damaged(out: Path, jobs: tuple[Run, ...], args: argparse.Namespace) -> None:
    """Archive under the queue lock before any worker checks its same-seed peers."""
    with study_lock(out):
        current = inspect(out, jobs, args)
        if current.errors:
            raise ValueError("; ".join(current.errors))
        if set(current.damaged) != set(jobs):
            raise ValueError("Checkpoint state changed after planning. Run the command again.")
        for job, reason in current.damaged.items():
            folder = job.folder(out)
            archive = folder.with_name(f"{job.key}-interrupted-{uuid4().hex}")
            folder.rename(archive)
            print(f"{job.key}: {reason}. Preserved {archive}. Restarting from epoch 1.", flush=True)


def configure(plan: Plan, args: argparse.Namespace, depths: tuple[int, ...]) -> None:
    jobs = grid(depths, plan.seeds, plan.models)
    try:
        selection = inspect(plan.out, jobs, args)
    except (ValueError, TypeError, KeyError, OSError, AttributeError) as exc:
        selection = Selection(errors=[f"MNIST depth: {exc}"])
    plan.blockers.extend(selection.errors)
    for job in jobs:
        plan.record(job.key, job in selection.curves, job.folder(plan.out).exists(), job in selection.diverged)
    # A divergence is a terminal outcome: only an explicit --repeat-diverged trains it again.
    repeats = [j for j in selection.diverged if args.repeat_diverged and not args.report]
    pending = [j for j in jobs if j not in selection.curves and (j not in selection.diverged or j in repeats)]
    new = 0 if args.report or selection.errors else len(pending) - len(selection.resumes) - len(repeats)
    plan.notes.extend((
        f"Clean MNIST | depths {list(depths)} | {EPOCHS} epochs × {BATCHES} batches | "
        f"New runs: {new}, resumes: {len(selection.resumes)}.",
        "Shared initialization per pair and four-layer static50 order per seed. "
        "Training metrics are weighted by examples; test metrics use frozen weights.",
        "Verified provenance does not imply numerical equivalence across machines.",
    ))
    waiting = sum(j not in selection.curves and j not in selection.diverged and j not in selection.interrupted
                  for j in jobs)
    plan.notes.append(f"Run states: complete {len(selection.curves)}, diverged {len(selection.diverged)}, "
                      f"interrupted {len(selection.interrupted)}, pending {waiting}.")
    if selection.diverged:
        plan.notes.append(
            f"Diverged runs (NaN/Inf): {len(selection.diverged)}. A divergence is a terminal outcome, "
            "without a result or imputation. "
            + (f"Repeated from scratch: {len(repeats)}; the failed runs move to runs/<key>-diverged-*." if repeats
               else "--resume does not repeat them; use run depth --repeat-diverged to repeat them from scratch."))
        plan.notes.extend(f"  {job.key}: {divergence.describe(curve.proof)}" for job, curve in selection.diverged.items())
        blocked: dict[int, set[int]] = {}
        for job in selection.diverged:
            if job not in repeats:
                blocked.setdefault(job.depth, set()).add(job.seed)
        if blocked:
            plan.notes.append("Paired contrasts without a complete pair: "
                              + "; ".join(f"depth {d}, seeds {sorted(s)}" for d, s in sorted(blocked.items())) + ".")
    missing_checkpoints = selection.restarts.difference(selection.damaged)
    if missing_checkpoints:
        plan.notes.append(f"Runs without checkpoints: {len(missing_checkpoints)}. Preserve them and restart from scratch.")
    for job, reason in selection.damaged.items():
        plan.notes.append(f"{job.key}: damaged checkpoint ({reason}). Preserve the run and restart at epoch 1.")
    if pending and not args.report and not selection.errors:
        plan.require(validation.MANIFEST, *validation.OPTIMIZED, validation.VENDOR / "train.py",
                     validation.VENDOR / "exp_static_corruptions.py")
        engine = ("original 2db791e (--original)" if args.original else
                  "optimized only with a valid receipt for this environment, otherwise original 2db791e")
        plan.notes.append(f"Training implementation: {engine}.")
    if args.report:
        missing = sum(any(Run(d, s, m) not in selection.curves for m in MODELS)
                      for d, s in product(depths, plan.seeds))
        if missing:
            plan.notes.append(f"Incomplete pairs: {missing}. Epoch-50 estimates include only complete pairs.")
        if not selection.curves and not selection.diverged:
            plan.blockers.append("No local depth outcomes. Use --output DIR for a depth study "
                                 "or --measurements ZIP_OR_FOLDER for Table S9.")
    if plan.blockers:
        return
    if selection.damaged:
        plan.before_run = partial(preserve_damaged, plan.out, tuple(selection.damaged), args)
    if args.report:
        plan.module(ANALYSIS, "--out", plan.out, "--depths", *depths,
                    "--seeds", *plan.seeds, "--models", *plan.models)
        return
    for job in pending:
        flags = []
        if args.resume:
            flags.append("--resume")
        if args.original:
            flags.append("--original")
        if args.device:
            flags.extend(("--device", args.device))
        if args.workers is not None:
            flags.extend(("--workers", str(args.workers)))
        stale = None
        if job in repeats:
            flags.append("--repeat-diverged")
            stale = selection.diverged[job].proof
        folder = job.folder(plan.out)
        plan.isolated[len(plan.commands)] = Isolated(
            job.key, folder / divergence.RECORD,
            lambda folder=folder, job=job, stale=stale: recorded(folder, job, stale),
            (f"paired contrast at depth {job.depth}, seed {job.seed}",))
        plan.module(TRAINER, "--out", plan.out, "--depth", job.depth, "--seed", job.seed,
                    "--model", job.model, *flags)
