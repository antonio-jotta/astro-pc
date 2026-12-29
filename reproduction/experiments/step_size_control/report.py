"""Recompute the rate study from raw measurements, without importing the trainer."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
from tempfile import TemporaryDirectory

import numpy as np

from analyze import SEEDS, STEPS, analyze, write_csv
from analyze_low_rate import analyze as followup_analysis, read_csv


MANIFEST = "0988afaaefc0a50f7de08f50407f97aa0ed6357f2ddc1a24a9e3cca3fccf77d7"
RATES = [0.075, 0.1125, 0.15, 0.225, 0.30, 0.45, 0.60, 0.90]
PILOT = list(range(1000, 1008))
MODELS = ("PC", "PC with fractional memory", "Astro-PC without pruning", "Astro-PC")
EFFECTS = ("Add fractional memory", "Add gain modulation", "Add pruning", "Astro-PC minus PC")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_archive(source):
    index = source / "manifest.csv"
    if digest(index) != MANIFEST:
        raise ValueError("Unexpected Supplementary Data Sheet 2 file index")
    for row in read_csv(index):
        path = source / row["file"]
        if path.stat().st_size != int(row["bytes"]) or digest(path) != row["sha256"]:
            raise ValueError(f"Data sheet checksum mismatch: {path}")


def verify_design(base, followup):
    protocol = json.loads((base / "protocol.json").read_text())
    extension = json.loads((followup / "protocol_H.json").read_text())
    expected = dict(seeds=list(SEEDS), checkpoints=list(STEPS), pilot_seeds=PILOT, pilot_grid=RATES,
                    epochs=3, batch_size=64, inference_steps=50, device="cpu", threads=1,
                    subset_seed=20260711, validation_seed=7, train_per_class=200,
                    validation_per_class=150, test_size=10000, original_rate=0.075,
                    conditions=dict(A="pc", B="memory", C="full", D="pc", E="memory", F="controller", G="full"))
    for key, value in expected.items():
        if protocol[key] != value:
            raise ValueError(f"Incompatible rate study: {key}")
    shared = ("seeds", "checkpoints", "torch", "numpy", "inputs_md5", "indices_sha256")
    settings = dict(arm="H", mode="controller", rate=0.075, controller=True, coupling=True,
                    leakage=True, pruning=False, memory=2, **{k: protocol[k] for k in shared})
    if any(extension[key] != value for key, value in settings.items()):
        raise ValueError("Incompatible H follow-up")
    with np.load(base / "indices.npz", allow_pickle=False) as indices:
        for name, key, size in (("train", "indices_sha256", 2000), ("validation", "validation_sha256", 1500)):
            values = indices[name]
            if (values.shape != (size,) or values.dtype.kind not in "iu" or
                    hashlib.sha256(values.astype("<i8").tobytes()).hexdigest() != protocol[key]):
                raise ValueError(f"Invalid {name} indices")
        all_indices = np.concatenate((indices["train"], indices["validation"]))
        if np.unique(all_indices).size != 3500 or all_indices.min() < 0 or all_indices.max() >= 60000:
            raise ValueError("Overlapping, repeated or out-of-range MNIST indices")

    # Recheck the selection independently of PyTorch and of the final test data.
    pilot = read_csv(base / "pilot.csv")
    observed = {(float(r["rate"]), int(r["seed"])): float(r["validation_ce"]) if r["validation_ce"] else None
                for r in pilot}
    if len(pilot) != len(observed) or set(observed) != {(r, s) for r in RATES for s in PILOT}:
        raise ValueError("Incomplete or duplicated pilot grid")
    scores = []
    for rate in RATES:
        values = [observed[rate, s] for s in PILOT]
        valid = [v for v in values if v is not None and math.isfinite(v)]
        mean = statistics.mean(valid) if len(valid) == len(PILOT) else None
        scores.append(dict(rate=rate, valid=len(valid), mean_validation_ce=mean))
    eligible = [(r["mean_validation_ce"], r["rate"]) for r in scores if r["mean_validation_ce"] is not None]
    if not eligible:
        raise ValueError("No learning rate has eight finite pilot scores")
    best = min(eligible)[1]
    selection = json.loads((base / "selection.json").read_text())
    if best != selection["selected_rate"] or selection["grid"] != scores:
        raise ValueError("Frozen rate does not match the validation results")
    return best


def verify_traces(base, followup):
    rows = read_csv(base / "metrics.csv") + read_csv(followup / "metrics_H.csv")
    diagnostics = {(r["arm"], int(r["seed"]), int(r["updates"])): (float(r["mean_gain"]), int(r["removed"]))
                   for r in rows if r["split"] == "train"}
    for arm in "CFGH":
        folder = followup if arm == "H" else base
        for seed in SEEDS:
            with np.load(folder / "traces" / f"{arm}-{seed:02}.npz", allow_pickle=False) as trace:
                gains = trace["gains"]
                if (gains.shape != (96, 5) or not np.isfinite(gains).all()
                        or ("removals" in trace) != (arm in "CG")):
                    raise ValueError(f"Invalid {arm} trace for seed {seed}")
                removals = trace["removals"][:, 0] if arm in "CG" else np.array([])
                for step in STEPS:
                    gain, count = diagnostics[arm, seed, step]
                    mean = float(gains[:step].mean(dtype=np.float64)) if step else 1.0
                    if not math.isclose(mean, gain, abs_tol=1e-8) or np.count_nonzero(removals <= step) != count:
                        raise ValueError(f"Inconsistent {arm} trace at seed {seed}, update {step}")


def tables(work):
    means = {r["arm"]: r for r in read_csv(work / "followup/mean_by_arm.csv")}
    contrasts = {r["contrast"]: r for part in ("base", "followup")
                 for r in read_csv(work / part / "paired_contrasts.csv") if r["metric"] == "test_accuracy_pp"}
    main, supplement = [], []
    for arms, comparisons in (("ABHC", ("B-A", "H-B", "C-H", "C-A")), ("DEFG", ("E-D", "F-E", "G-F", "G-D"))):
        for arm, model in zip(arms, MODELS):
            row = means[arm]
            main.append(dict(model=model, arm=arm, rate=row["rate"], n_seeds=row["n_seeds"],
                             test_accuracy_pct=row["test_accuracy_pct"], train_ce=row["train_ce"]))
        for key, label in zip(comparisons, EFFECTS):
            row = contrasts[key]
            supplement.append(dict(comparison=label, contrast=key, rate=means[key[0]]["rate"],
                                   n_pairs=row["n_pairs"], mean_diff=row["mean_diff"],
                                   ci95_low=row["ci95_low"], ci95_high=row["ci95_high"]))
    write_csv(work / "table5.csv", main)
    write_csv(work / "table_s10.csv", supplement)


def compare(path, control):
    actual, original = read_csv(path), read_csv(control)
    if len(actual) != len(original):
        raise ValueError(f"Unexpected row count: {path.name}")
    for row, expected in zip(actual, original):
        if row.keys() != expected.keys():
            raise ValueError(f"Unexpected columns: {path.name}")
        for key, value in row.items():
            if value != expected[key] and not math.isclose(float(value), float(expected[key]),
                                                           rel_tol=1e-8, abs_tol=1e-12):
                raise ValueError(f"Recomputed {path.name} differs in {key}")


def rebuild(source, out, in_place=False):
    archived = (source / "manifest.csv").is_file()
    if archived:
        verify_archive(source)
    if (source == out) != in_place or archived and out.is_relative_to(source):
        raise ValueError("Use a separate output directory for reports")
    marker = out / "step_size_report.json"
    if marker.is_symlink():
        raise ValueError(f"Unsafe report marker: {marker}")
    previous = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {}
    if marker.exists() and (not isinstance(previous, dict) or previous.get("source") != str(source)
                            or not isinstance(previous.get("outputs"), list)
                            or previous.get("manifest_sha256") != (MANIFEST if archived else None)):
        raise ValueError("Unrecognized report or different input study. Choose a fresh output directory.")
    base, followup = source / "base", source / "followup"
    best = verify_design(base, followup)
    verify_traces(base, followup)
    with TemporaryDirectory(prefix="astro-rates-") as tmp:
        work = Path(tmp)
        # The two original analyses write alongside their inputs. Isolate them
        # and publish only derived files, even when reading an existing run.
        for part, files, arm in (("base", ("metrics.csv", "selection.json"), "C"),
                                 ("followup", ("metrics_H.csv", "protocol_H.json"), "H")):
            dest = work / part
            (dest / "traces").mkdir(parents=True)
            for name in files:
                shutil.copyfile(source / part / name, dest / name)
            for seed in SEEDS:
                name = f"traces/{arm}-{seed:02}.npz"
                shutil.copyfile(source / part / name, dest / name)
        analyze(work / "base")
        followup_analysis(work / "base", work / "followup")
        summaries = [p.relative_to(work) for p in work.glob("*/*.csv")
                     if p.name not in ("metrics.csv", "metrics_H.csv")]
        if archived:
            for name in summaries:
                compare(work / name, source / name)
        tables(work)
        outputs = sorted(p.as_posix() for p in [*summaries, Path("table5.csv"), Path("table_s10.csv")])
        for name in outputs:
            target = out / name
            if (target.is_symlink() or not target.resolve().is_relative_to(out)
                    or target.exists() and name not in previous.get("outputs", [])):
                raise ValueError(f"Existing or unsafe output: {target}. Choose a fresh directory.")
        for name in outputs:
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(work / name, out / name)
        result = dict(source=str(source), selected_rate=best, pilot_fits=64, evaluation_fits=200,
                      manifest_sha256=MANIFEST if archived else None, outputs=outputs)
        marker.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"PC validation rate {best}. Tables 5 and S10 written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--in-place", action="store_true", help="Finish a new training run in its own directory")
    args = parser.parse_args()
    rebuild(args.input.resolve(), args.output.resolve(), args.in_place)
