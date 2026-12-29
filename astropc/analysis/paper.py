"""Rebuild paper measurements from checked, local observations. No training entry points."""

import argparse
import csv
import json
from pathlib import Path
import shutil
from statistics import fmean
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from astropc import runners
from astropc.analysis import measurements
from astropc.registry import QUEUES, MEASUREMENT_REPORTS, ROOT, STAGES, TESTING
from reproduction.experiments import run_experiments as queue
from reproduction.experiments.records import digest, read_record
from reproduction.paper import ablations


PAPER = ROOT / "reproduction" / "paper"
SOURCES = PAPER / "sources.json"


def verify_code():
    for name, record in read_record(SOURCES).items():
        if digest(ROOT / name) != record["sha256"]:
            raise ValueError(f"Reference source differs from the published input: {name}")


def run(script: Path, *args: Path | str, cwd: Path = ROOT) -> None:
    subprocess.run([sys.executable, "-B", str(script), *map(str, args)], cwd=cwd, check=True)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict], count: int) -> None:
    if len(rows) != count:
        raise ValueError(f"{path.name}: expected {count} rows, found {len(rows)}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_table(out: Path, name: str, rows: list[dict], count: int) -> None:
    write_csv(out / f"table{name}.csv", rows, count)


def matched_tables(out: Path, *, partial=False) -> None:
    def panel(name, selected, expected):
        if selected or not partial:
            write_table(out, name, selected, len(selected) if partial else expected)

    rows = read_csv(out / "contrasts.csv")
    clean = {
        "clean2000": ("train_ce_96", "test_ce_96", "test_acc_96", "train_auc"),
        "clean60000": ("train_ce_938", "test_ce_938", "test_acc_938"),
        "frozen50": ("train_ce", "test_ce", "test_acc"),
    }
    panel("4", [r for r in rows if r["metric"] in clean.get(r["stage"], ())], 10)
    panel("6", [r for r in rows if r["stage"] == "static50"], 6)
    panel("7", [r for r in rows if r["stage"] == "fgsm50" and r["metric"].startswith("fgsm_ce_")], 6)
    panel("_s1", [r for r in rows if r["metric"].startswith("fgsm_accuracy_")], 6)
    fields = ("stage", "metric", "comparator", "n", "mean_astro", "mean_comparator", "sd_astro",
              "sd_comparator", "delta", "lo", "hi", "sd_delta", "positive", "negative", "ties",
              "p_t", "p_flip", "p_t_holm", "p_flip_holm")
    panel("9", [{k: r[k] for k in fields} for r in rows if r["family"].endswith("_T9")], 24)


def xor_sweep_tables(sweep: Path, out: Path, seeds: set[int]) -> None:
    summary = read_csv(sweep / "group_summary.csv")
    if len(summary) != 42 or any(int(r["n"]) != len(seeds) for r in summary):
        raise ValueError("Incomplete XOR sweep cohort")
    selected = [{"steps": r["steps"], "variant": r["variant"], "reached": r["reached"],
                 "restricted_updates": r["restricted_updates_mean"],
                 "test_accuracy_pct": str(100 * float(r["test_acc_mean"]))}
                for r in summary if r["variant"] in ("PC", "Full", "Passive")]
    write_table(out, "3", selected, 18)
    reached = {(r["steps"], r["variant"]): r["reached"] for r in summary}
    contrasts = read_csv(sweep / "paired_contrasts.csv")
    for name, budgets in (("_s3", ("1", "2", "3")), ("_s4", ("5", "10", "50"))):
        panel = [{**r, "reached_full": reached[r["budget"], "Full"],
                  "reached_comparator": reached[r["budget"], r["comparator"]]}
                 for r in contrasts if r["budget"] in budgets]
        write_table(out, name, panel, 36)

    diagnostics = read_csv(sweep / "gradient_seed_summary.csv")
    rows = []
    for steps in sorted({r["steps"] for r in diagnostics}, key=int):
        group = [r for r in diagnostics if r["steps"] == steps]
        if len(group) != len(seeds) or {int(r["seed"]) for r in group} != seeds:
            raise ValueError(f"Unpaired diagnostic seeds at {steps} steps")
        row = {"steps": steps}
        for metric in ("drift_general", "drift_active", "error_active", "descent"):
            row[metric + "_pct"] = str(100 * fmean(float(r[metric]) for r in group))
        row["mean_tick_q95"] = str(fmean(float(r["tick_change_inf_q95"]) for r in group))
        row["max_tick"] = str(max(float(r["tick_change_inf_max"]) for r in group))
        rows.append(row)
    write_table(out, "_s5", rows, 6)


def companion_table(folder: Path, section: str, out: Path) -> None:
    if section == "mnist-replay":
        write_table(out, "5", [r for r in read_csv(folder / "analysis/endpoint_contrasts.csv")
                               if r["split"] == "train" and r["metric"] == "ce" and r["arm_a"] == "full_live"], 8)
        return
    rows = read_csv(folder / "seed_metrics.csv")
    variants = {"PC", "Full", "Passive", "NoMemory", "NoCoupling", "NoLeak", "NoPrune"}
    if len(rows) != 168 or {(int(r["seed"]), int(r["steps"]), r["variant"]) for r in rows} != {
            (s, n, v) for s in range(12) for n in (1, 50) for v in variants}:
        raise ValueError("Incomplete Table S6 grid")
    distractors = read_csv(folder / "contrasts.csv")
    fields = ("contrast", "mean_diff", "ci95_lo", "ci95_hi", "n_positive", "n_negative", "sign_p", "holm_p")
    write_table(out, "_s6", [{k: r[k] for k in fields} for r in distractors], 13)


def return_table(out: Path, protocols=("switch60000", "switch512")) -> None:
    from reproduction.paper.returns import VISITS

    summaries = read_csv(out / "decomposition.csv")
    selected = {(r["protocol"], r["metric"]): r for r in summaries
                if r["n"] == "25" and r["comparator"] == "PC"}
    fields = ("protocol", "metric", "reference", "astro", "delta", "lo", "hi", "r")
    rows = [{k: selected[p, metric][k] for k in fields} for p in protocols for metric in VISITS]
    write_table(out, "_s2", rows, 6 * len(protocols))


def passive_comparisons(obs, out):
    """Five matched controls stand apart from the 25-pair Table 10 family."""
    import numpy as np
    from reproduction.paper import matched

    rows = []
    for metric in ("clean_accuracy_pp", "mean_corrupted_accuracy_pp", "fgsm_ce_005"):
        seeds = [s for s in range(5) if all((s, m, metric) in obs.values
                                         for m in (ablations.ASTRO, ablations.PASSIVE))]
        if len(seeds) >= 2:
            a, b = [np.array([obs.values[s, m, metric] for s in seeds])
                    for m in (ablations.ASTRO, ablations.PASSIVE)]
            rows.append(dict(metric=metric, n=len(seeds), seeds=",".join(map(str, seeds)),
                             **matched.summarize(a, b, grid=12000 if "accuracy" in metric else None)))
    if rows:
        write_csv(out / "passive_controls.csv", rows, len(rows))


def paired_curves(out: Path):
    # Use the pinned computation. The four curves do not require a separate frozen evaluation.
    from reproduction.experiments.testing.mnist.s3 import plot
    import matplotlib.pyplot as plt

    dest = out / "s2"
    dest.mkdir(exist_ok=True)
    # The pinned Figure S2 script expects two input names from the manuscript.
    # Expose those only inside a temporary directory, never in the published report.
    with TemporaryDirectory(prefix="astro-curves-") as tmp:
        plot.DATA = Path(tmp)
        shutil.copyfile(out / "epochs.csv", plot.DATA / "epocas.csv")
        curves = plot.summarize_curves()
        plot.write_csv(dest / "curves.csv", curves["PC"] + curves["Astro-PC"])
        if sum(r["stage"] == "frozen50" and r["metric"] == "train_ce"
               for r in read_csv(out / "per_seed.csv")) == 50:
            shutil.copyfile(out / "per_seed.csv", plot.DATA / "por_seed.csv")
            plot.write_csv(dest / "paired_epoch50.csv", plot.frozen_losses())
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.1, "axes.titlesize": 10.7,
                         "axes.titlelocation": "left", "axes.titleweight": "semibold", "axes.titlepad": 8,
                         "xtick.labelsize": 8.2, "ytick.labelsize": 8.2, "legend.fontsize": 8.6,
                         "text.color": "#242A30", "axes.labelcolor": "#242A30", "pdf.fonttype": 42,
                         "lines.scale_dashes": False}):
        plot.render(dest, curves)


def publish(staged: Path, out: Path, result: dict):
    if result["section"] == "paper":
        from .paper_index import write_index
        write_index(staged, result)
    result["outputs"] = sorted(p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file())
    marker = out / "reconstruction.json"
    previous = read_record(marker) if marker.exists() else {}
    if previous:
        for key in ("section", "mode", "source", "measurements", "switching_coupling"):
            if previous.get(key) != result.get(key):
                raise ValueError(f"Different {key}. Choose a fresh --output directory.")
        if set(previous["outputs"]) - set(result["outputs"]):
            raise ValueError("This report would leave stale outputs. Choose a fresh --output directory.")
    for name in result["outputs"]:
        target = out / name
        if target.exists() and name not in previous.get("outputs", ()):
            raise ValueError(f"Existing unmarked result: {target}. Choose a fresh --output directory.")
        if not target.resolve().is_relative_to(out.resolve()):
            raise ValueError(f"Unsafe report path: {target}")
    shutil.copytree(staged, out, dirs_exist_ok=True)
    queue.atomic_text(marker, json.dumps(result, indent=2) + "\n")
    print(f"{result['mode']}: {len(result['outputs'])} files in {out}")
    if "index.html" in result["outputs"]:
        print(f"Open {out / 'index.html'}")
    if result.get("partial"):
        print("PARTIAL. Missing pairs or inputs are listed in reconstruction.json.")
        for stage, missing in result.get("missing", {}).items():
            print(f"  {stage}: {missing}")


def illustrations(out: Path):
    from .xor import memory
    for name in ("tripartite_synapse.jpg", "astro_pc-scheme.png"):
        shutil.copyfile(ROOT / "docs" / name, out / name)
    memory(out / "figure3")


def revised_tables(staged: Path, result: dict, *, local: Path | None = None):
    """Apply manuscript numbering only after the original Sheet 1 checks."""
    archived = local is None
    verified = result.get("verified_tables", {})
    for number in range(11, 4, -1):
        table = staged / f"table{number}.csv"
        if table.is_file():
            table.rename(staged / f"table{number + 1}.csv")
            if archived:
                verified[f"{number + 1:02}"] = verified.pop(f"{number:02}")

    source = runners.RATE_DATA if archived else local / "mnist-step-size"
    if archived:
        if not (source / "manifest.csv").is_file():
            raise ValueError("Missing Supplementary Data Sheet 2 manifest")
    else:
        missing = [p.relative_to(source).as_posix() for group in runners.rate_inputs(source)
                   for p in group if not p.is_file()]
        if missing:
            result["missing"]["mnist-step-size"] = dict(tables=["5", "S10"], files=missing)
            return
    with TemporaryDirectory(prefix="astro-rate-tables-") as tmp:
        work = Path(tmp)
        run(runners.RATE_SCRIPTS / "report.py", "--input", source, "--output", work)
        study = read_record(work / "step_size_report.json")
        study.pop("outputs")
        result["mnist-step-size"] = study
        for folder in ("base", "followup"):
            shutil.copytree(work / folder, staged / "mnist-step-size" / folder)
        for code, name in (("05", "table5.csv"), ("S10", "table_s10.csv")):
            shutil.copyfile(work / name, staged / name)
            if archived:
                verified[code] = len(read_csv(staged / name))


def reference_report(source: Path, out: Path, section: str):
    from . import supplement

    if out.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose an output directory outside the supplement")
    with measurements.inputs(source) as (folder, meta), TemporaryDirectory(prefix="astro-paper-") as tmp:
        verify_code()
        staged = Path(tmp)
        result = dict(section=section, mode="Frontiers Supplementary Data Sheet 1",
                      source=str(source.resolve()), version=meta["edition"], partial=False,
                      measurements=dict(manifest_sha256=measurements.MANIFEST_SHA256,
                                        index_sha256=meta["manifest_sha256"],
                                        files=meta["data_files"], csv_rows=meta["csv_data_rows"]))
        supplement.rebuild(folder, staged, section, result)
        if section == "paper":
            revised_tables(staged, result)
            result["mode"] = "Frontiers Supplementary Data Sheets 1 and 2"
        publish(staged, out, result)


def local_companions(source: Path, staged: Path, section: str, result: dict):
    from . import xor

    full = section == "paper"
    if full:
        illustrations(staged)
    for name, target in (("xor", "xor"), ("xor-smoothing", "s1"), ("xor-sweep", "xor-sweep"),
                         ("xor-distractors", "xor-distractors"), ("mnist-replay", "replay")):
        if not full and section != name:
            continue
        folder = source / name if (source / name).is_dir() else source
        dest = staged / target if full else staged
        if name == "xor":
            run_dir = folder / "xor_seed0" if (folder / "xor_seed0").exists() else folder
            if all((run_dir / file).is_file() for file in (xor.STREAM, "config.json", "metrics.csv")):
                result["xor"] = xor.diagnostic(run_dir, dest)
                continue
        elif name == "xor-smoothing":
            if all((folder / f"smoothing_xor__lambda_a_{key}__seed0" / file).is_file()
                   for key in xor.RATES for file in (xor.STREAM, "config.json")):
                result["s1"] = xor.smoothing(folder, dest)
                continue
        elif name == "mnist-replay":
            if all((folder / budget).is_dir() for budget in ("short", "full")):
                metadata = folder / "reconstruction.json"
                seeds = read_record(metadata).get("seeds", list(range(5))) if metadata.is_file() else list(range(5))
                absent = []
                for budget in ("short", "full"):
                    for s in seeds:
                        for arm in ("full_live", "donor_live", "self_replay", "donor_replay",
                                    "donor_gains_own_mask", "mean_gain_own_mask", "self_no_memory"):
                            key = f"{arm}_{s + 1000 if arm == 'donor_live' else s}"
                            files = ["metrics.csv"]
                            if arm.endswith("_live"):
                                files.append("schedule.npz")
                            elif budget == "full":
                                files.append("fgsm.csv")
                            if arm == "self_replay":
                                files.append("mismatch_ticks.csv")
                            for file in files:
                                path = Path(budget) / key / file
                                if not (folder / path).is_file():
                                    absent.append(path.as_posix())
                                    continue
                                (dest / path.parent).mkdir(parents=True, exist_ok=True)
                                shutil.copyfile(folder / path, dest / path)
                if absent:
                    result["missing"][name] = absent
                    continue
                if seeds != list(range(5)):
                    result["missing"]["replay recipients"] = sorted(set(range(5)) - set(seeds))
                    run(queue.EXPERIMENTS_DIR / "controls.py", "replay", "--seeds", *seeds, "--out", dest)
                else:
                    for script in ("analysis", "describe_traces", "mismatch_stats", "fgsm_replay"):
                        run(TESTING / "training/replay" / f"{script}.py", dest)
                companion_table(dest, name, staged)
                continue
        elif (folder / "protocol.json").is_file() and (folder / "seed_metrics.csv").is_file():
            protocol = read_record(folder / "protocol.json")
            sweep = name == "xor-sweep"
            # Consolidated MNIST and XOR exports can have the same two filenames.
            matches = "budgets" in protocol if sweep else isinstance(protocol.get("inference_steps"), list)
            if full and folder == source and not matches:
                result["missing"][name] = "no measurements"
                continue
            files = ["protocol.json", "seed_metrics.csv"]
            if sweep:
                files.extend(("gradient_drift.csv.gz", "mismatch_ticks.csv.gz"))
            if missing := [file for file in files if not (folder / file).is_file()]:
                result["missing"][name] = missing
                continue
            dest.mkdir(exist_ok=True)
            for file in files:
                shutil.copyfile(folder / file, dest / file)
            if sweep:
                seeds = protocol["seeds"]
                if not set(seeds) <= set(range(25)):
                    raise ValueError("Unexpected XOR evaluation seeds")
                if set(seeds) != set(range(25)):
                    result["missing"]["xor-sweep seeds"] = sorted(set(range(25)) - set(seeds))
                subprocess.run([sys.executable, "-B", "-m", "reproduction.experiments.xor_sweep",
                                "--components", str(TESTING / "components"), "--out", str(dest),
                                "--seeds", *map(str, seeds), "--report-only"], cwd=ROOT, check=True)
                if full:
                    xor_sweep_tables(dest, staged, set(seeds))
            else:
                if protocol.get("inference_steps") != [1, 50] or protocol["config"]["epochs"] != 24:
                    raise ValueError("Incompatible distractor protocol")
                run(TESTING / "components/analyze.py", dest)
                companion_table(dest, name, staged)
            continue
        result["missing"][name] = "no complete numerical records"


def local_report(source: Path, out: Path, section: str, seeds=(), models=()):

    if not source.is_dir():
        raise ValueError(f"Expected a local run directory: {source}")
    with TemporaryDirectory(prefix="astro-local-") as tmp:
        staged = Path(tmp)
        result = dict(mode="local runs only", section=section, source=str(source.resolve()), missing={})
        if section in ("paper", *MEASUREMENT_REPORTS, *STAGES, *QUEUES):
            from .local import analyze
            analyze(source, staged, section, result, seeds, models)
        local_companions(source, staged, section, result)
        if section == "paper":
            revised_tables(staged, result, local=source)
        result["partial"] = bool(result["missing"])
        if section != "paper" and not any(staged.iterdir()):
            print(f"No complete measurements in {source}.")
        publish(staged, out, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=("paper", *MEASUREMENT_REPORTS, *STAGES, *QUEUES,
                                             "xor", "xor-smoothing", "xor-sweep", "xor-distractors",
                                             "mnist-replay", "depth"))
    parser.add_argument("--out", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path)
    source.add_argument("--measurements", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=())
    parser.add_argument("--models", nargs="+", default=())
    args = parser.parse_args()
    try:
        if args.input:
            local_report(args.input, args.out, args.section, args.seeds, args.models)
        else:
            if not args.measurements:
                raise ValueError("Provide --measurements ZIP_OR_FOLDER or --input RUNS")
            reference_report(args.measurements, args.out, args.section)
    except (OSError, ValueError, KeyError, ImportError, BadZipFile, csv.Error, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
