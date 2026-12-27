"""Read-only checks of completed MNIST queue exports. Never load checkpoints."""

from collections import defaultdict
import csv
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, Path as ZipPath, ZipFile
import zlib

from reproduction.experiments import run_experiments as queue
from reproduction.experiments.records import (MD5, TASK, check_archive, read_record, receipt_attempt,
                                           recorded_worker, require)


ENVIRONMENT = ("python", "torch", "cuda", "numpy", "gpu")
ARCHIVE_ERRORS = (OSError, BadZipFile, EOFError, zlib.error, RuntimeError, ValueError, KeyError, csv.Error, TypeError)


def archive_strength(root: ZipPath, stage: str) -> float | None:
    if stage == "switch512":
        return read_record(root / "data/protocol.json")["coupling"]
    if stage == "switch60000":
        manifest = read_record(root / "data/context_manifest.json")
        for spec in manifest["variants"]:
            settings = {**manifest["base_config"], **spec["overrides"]}
            if settings["astro_controller_state_coupling_enabled"]:
                return settings["astro_controller_state_coupling_strength"]
    return None


def scientific_records(root: ZipPath, stage: str, seed: int, variant: str | None) -> list[dict]:
    files = queue.results(stage, seed, root, variant)
    with files[0].open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@dataclass
class Audit:
    errors: list[str] = field(default_factory=list)
    warnings: set[str] = field(default_factory=set)
    environments: dict[tuple, list[str]] = field(default_factory=lambda: defaultdict(list))
    implementations: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    scores: dict[tuple, dict[str, tuple[float, float]]] = field(default_factory=lambda: defaultdict(dict))
    inputs: dict[tuple, dict] = field(default_factory=dict)
    receipts: int = 0
    switching_strength: float | None = None

    def inspect(self, archive: ZipFile, key: str, job: tuple, folder: Path | None) -> None:
        check_archive(archive)
        stage, seed, variant = job
        root = ZipPath(archive)
        rows = scientific_records(root, stage, seed, variant)
        strength = archive_strength(root, stage)
        if strength is not None:
            if self.switching_strength is not None and strength != self.switching_strength:
                raise ValueError("Mixed switching protocols")
            self.switching_strength = strength
        env = read_record(root / "environment.json") if "environment.json" in archive.namelist() else {}
        worker = recorded_worker(env)
        if "training.json" in archive.namelist() or "evaluation.json" in archive.namelist():
            self.check_evidence(archive, stage, seed, variant)
        if folder is not None and receipt_attempt(folder, key, archive) is not None:
            self.receipts += 1
        if stage.startswith("clean") or stage == "switch512":
            protocol = read_record(root / "data" / "protocol.json")
            for name in ("torch", "numpy"):
                if name in protocol and env.setdefault(name, protocol[name]) != protocol[name]:
                    self.warnings.add(f"{key}: {name} differs between protocol and environment.json")
        identity = tuple(str(env.get(k) or "?") for k in ENVIRONMENT)
        self.environments[identity].append(key)
        self.implementations[worker].append(key)
        for row in rows:
            if (stage == "static50" and row["corruption"] == "clean"
                    or stage == "fgsm50" and float(row["epsilon"]) == 0):
                self.scores[seed, row["model_name"]][stage] = float(row["test_acc"]), float(row["test_loss"])
            elif stage == "frozen50" and row["split"] == "test":
                self.scores[seed, row["run"].split("__seed")[0]][stage] = (
                    float(row["accuracy"]), float(row["frozen_ce"]))

    def check_evidence(self, archive: ZipFile, stage: str, seed: int, variant: str | None) -> None:
        def digest(name: str) -> str:
            return sha256(archive.read(name)).hexdigest()

        root = ZipPath(archive)
        if stage in ("fgsm50", "frozen50"):
            record = read_record(root / "evaluation.json")
            result = "frozen_epoch50.csv" if stage == "frozen50" else "data/fgsm_mnist_raw_results.csv"
            require(record, stage=stage, result=digest(result))
            inputs = record["inputs"]
        else:
            inputs = read_record(root / "training.json")
            if stage == "clean60000":
                require(inputs, **{name: digest("data/" + name) for name in ("metrics.csv", "protocol.json")})
                return
            require(inputs, scores=digest("data/corrupted_mnist_raw_results.csv"))
            for model in queue.models_for(stage, variant):
                prefix = f"data/runs/{model}__seed{seed}/"
                require(inputs["runs"][model], config=digest(prefix + "config.json"), epochs=digest(prefix + "metrics.csv"))
        require(inputs, seed=seed, epoch=50, mnist=MD5)
        if (set(inputs["runs"]) != set(queue.models_for(stage, variant))
                or self.inputs.setdefault((seed, variant), inputs) != inputs):
            raise ValueError("Different static50 inputs in training and evaluation evidence")

    def cohort(self, inputs: list[Path], seeds: list[int], ablations: bool, *, comparator: bool = False) -> None:
        jobs = {queue.key(*job): job for job in queue.plan(seeds, ablations)
                if not comparator or job[0] in ("static50", "fgsm50", "switch60000")}
        seen, valid = set(), set()

        def task(key: str, source: Path | BytesIO, folder: Path | None = None) -> None:
            match = TASK.fullmatch(key)
            if match and int(match[2]) not in seeds:
                return
            if key not in jobs:
                if not comparator or not match or match[1] not in queue.TITLES:
                    self.errors.append(f"Unexpected task: {key}")
                return
            if key in seen:
                self.errors.append(f"Duplicate task: {key}")
                return
            seen.add(key)
            try:
                with ZipFile(source) as archive:
                    self.inspect(archive, key, jobs[key], folder)
                valid.add(key)
            except ARCHIVE_ERRORS as exc:
                self.errors.append(f"{key}: {exc}")

        for path in inputs:
            if path.is_dir():
                if ablations and (path / "ablations").is_dir():
                    path = path / "ablations"
                exports = path / "archives" if (path / "archives").is_dir() else path
                folder = exports.parent if exports.name == "archives" else path
                for file in sorted(exports.glob("*.zip")):
                    task(file.stem, file, folder)
                for key in jobs:
                    if ((folder / "tasks" / key / "completed.json").is_file()
                            and not (exports / f"{key}.zip").is_file()):
                        self.errors.append(f"{key}: receipt without local ZIP")
            elif TASK.fullmatch(path.stem):
                task(path.stem, path)
            else:
                try:
                    with ZipFile(path) as bundle:
                        check_archive(bundle)
                        members = [n for n in bundle.namelist() if n.endswith(".zip")]
                        if not members:
                            raise ValueError("No task ZIPs in bundle")
                        for member in members:
                            task(PurePosixPath(member).stem, BytesIO(bundle.read(member)))
                except ARCHIVE_ERRORS as exc:
                    self.errors.append(f"{path}: {exc}")

        missing = sorted(jobs.keys() - seen)
        if missing:
            self.errors.append("Missing tasks: " + ", ".join(missing))
        observed = {jobs[k][1] for k in valid}
        variants = {m for k in valid for m in queue.models_for(jobs[k][0], jobs[k][2])}
        expected = {m for stage, _, variant in jobs.values() for m in queue.models_for(stage, variant)}
        incomplete = {jobs[k][1] for k in jobs.keys() - valid} & observed
        print("Ablations" if ablations else "Main", f"valid={len(valid)}/{len(jobs)}",
              f"seeds={sorted(observed)} missing={sorted(set(seeds) - observed)} partial={sorted(incomplete)}",
              f"variants={sorted(variants)} missing={sorted(expected - variants)}")

    def report(self) -> int:
        matched = 0
        for (seed, model), scores in self.scores.items():
            if "static50" in scores and "fgsm50" in scores:
                matched += 1
                if scores["static50"] != scores["fgsm50"]:
                    self.errors.append(f"seed {seed} {model}: FGSM epsilon=0 differs from clean (accuracy, loss)")
            if "static50" in scores and "frozen50" in scores:
                clean, frozen = scores["static50"], scores["frozen50"]
                if clean[0] != frozen[0] or abs(clean[1] - frozen[1]) >= 1e-6:
                    self.errors.append(f"seed {seed} {model}: frozen50 differs from clean (accuracy, loss)")
        print(f"Matched FGSM/clean pairs: {matched}; local receipts verified: {self.receipts}")
        if self.implementations:
            print("Implementation:", ", ".join(f"{name}={len(tasks)}" for name, tasks in sorted(self.implementations.items())),
                  "(optimized runs require a validation receipt for the same environment)")
        for values, tasks in self.environments.items():
            print("Environment:", " ".join(f"{k}={v}" for k, v in zip(ENVIRONMENT, values)),
                  f"({len(tasks)} tasks, e.g. {tasks[0]})")
            if "?" in values:
                self.warnings.add("Incomplete environment metadata; compatibility cannot be certified")
        for key, values in zip(ENVIRONMENT, zip(*self.environments)):
            if len(set(values) - {"?"}) > 1:
                self.warnings.add(f"Comparator environments differ: {key}; do not attribute differences solely to models")
        for warning in sorted(self.warnings):
            print("WARNING:", warning)
        for error in self.errors:
            print("ERROR:", error)
        return int(bool(self.errors))
