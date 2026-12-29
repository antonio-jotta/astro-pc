"""Recompute the Frontiers results from individual observations and verify the exports."""

from collections import defaultdict
import csv
import gzip
from itertools import product
import math
from pathlib import Path
import shutil
from statistics import fmean
from tempfile import TemporaryDirectory

from astropc.registry import SEVEN, TESTING
from reproduction.experiments import records, run_experiments as queue
from reproduction.experiments.switch_protocol import COUPLING, small_protocol
from reproduction.paper import matched
from . import local, mnist_depth, paper, xor

SEEDS = range(25)
BUDGETS = (1, 2, 3, 5, 10, 50)
VARIANTS = ("PC", "Full", "Passive", "NoMemory", "NoCoupling", "NoLeak", "NoPrune")
TABLE_KEYS = {
    "03": "steps variant", "04": "stage metric", "05": "budget contrast", "06": "metric",
    "07": "metric", "08": "model metric", "09": "stage metric comparator", "10": "metric comparator",
    "11": "panel model metric", "S1": "metric", "S2": "protocol metric",
    "S3": "metric budget comparator", "S4": "metric budget comparator", "S5": "steps",
    "S6": "contrast", "S9": "depth model",
}


def index(rows, keys, name, expected=None):
    """Require one observation for each design key before computing contrasts."""
    result = {}
    for row in rows:
        key = tuple(str(row[k]) for k in keys.split())
        if key in result:
            raise ValueError(f"{name}: duplicate key {key}")
        result[key] = row
    if expected is not None:
        required = {tuple(map(str, key)) for key in expected}
        if result.keys() != required:
            raise ValueError(f"{name}: incomplete or unexpected grid, e.g. {next(iter(required ^ result.keys()))}")
    return result


def compare(actual, control, keys, *, subset=False):
    """Use controls only after calculation. Never read a statistic to fill an output."""
    computed = paper.read_csv(actual) if isinstance(actual, Path) else actual
    expected = paper.read_csv(control)
    left = index(computed, keys, control.name)
    right = index(expected, keys, control.name)
    if not right or left.keys() != right.keys():
        raise ValueError(f"{control.name}: mismatched result keys")
    for key, row in right.items():
        values = left[key]
        if not row.keys() <= values.keys() or not subset and values.keys() != row.keys():
            raise ValueError(f"{control.name}: inconsistent columns {values.keys() ^ row.keys()}")
        for field, value in row.items():
            current = str(values[field])
            if current == value:
                continue
            if (not value or not current or
                    not math.isclose(float(current), float(value), rel_tol=1e-10, abs_tol=1e-11)):
                raise ValueError(f"{control.name} {key} {field}: computed {current}, expected {value}")


def verify_tables(root, out):
    verified = {}
    for code, keys in TABLE_KEYS.items():
        name = f"table{int(code)}" if code.isdigit() else f"table_{code.lower()}"
        actual = out / (name + ".csv")
        if actual.is_file():
            compare(actual, root / f"tables/table_{code}.csv", keys)
            verified[code] = len(paper.read_csv(actual))
    return verified


def _switching(root, panel):
    protocol = records.read_record(root / "protocol.json")
    records.require(protocol, seeds=list(SEEDS), schedule=list(queue.CONTEXTS) * 3, epochs_per_block=2,
                    batch_size=64, hidden=[256, 256, 256, 128], inference_steps=50,
                    state_coupling_strength=COUPLING,
                    models_with_coupling=list(SEVEN[3:]), models_without_coupling=list(SEVEN[:3]))
    records.require(protocol["corruption_parameters"], brightness_delta=.25, gaussian_std=.275,
                    motion_kernel=11, pixel_size=5)
    records.require(protocol["switch60000"], models=list(SEVEN), train_images=60000, test_images=10000,
                    updates_per_block=1876)
    local.check_switching_noise(protocol, local.SWITCHES)
    small = small_protocol()
    records.require(protocol["switch512"], models=list(queue.THREE), train_images=512, test_images=1000,
                    updates_per_block=16, train_selection_seed=941123, test_selection_seed=942123,
                    images_hashes=small["images_hashes"], shuffle_seed=small["shuffle_seed"])
    # The pinned sheet manifest covers both files. Also check the export's own binding.
    checksum = records.digest(root / "evaluations.csv")
    if "evaluations_sha256" in protocol:
        records.require(protocol, evaluations_sha256=checksum)
    groups = local.switching_rows(paper.read_csv(root / "evaluations.csv"))
    design = {"switch60000": SEVEN, "switch512": queue.THREE}
    expected = {(stage, s, m) for stage, models in design.items() for s in SEEDS for m in models}
    if not groups or set(groups) != expected:
        raise ValueError("Expected 250 switching runs with all 25 seeds for each method and budget")
    for stage, models in design.items():
        for seed in SEEDS:
            panel.ingest_models(stage, seed, models, [r for m in models for r in groups[stage, seed, m]])
    # Store a portable identifier for both the ZIP and the extracted input.
    panel.sources = {"mnist/switching/evaluations.csv": checksum}


def _static(root, panel):
    for folder, stages in (("clean", ("clean2000", "clean60000", "frozen50")),
                           ("static_corruptions", ("static50",)), ("fgsm", ("fgsm50",))):
        rows = paper.read_csv(root / folder / "seed_metrics.csv")
        if {r["stage"] for r in rows} != set(stages):
            raise ValueError(f"Unexpected MNIST protocol in {folder}")
        for stage in stages:
            group = [r for r in rows if r["stage"] == stage]
            metrics = {r["metric"] for r in group}
            index(group, "metric model seed", stage, product(metrics, matched.PAIR, SEEDS))
            for r in group:
                panel.put(stage, r["metric"], r["model"], int(r["seed"]), float(r["value"]))
    for s, m in product(SEEDS, matched.PAIR):
        v = panel.values
        losses = [v["clean2000", f"train_ce_{step}", m][s] for step in (0, 32, 64, 96)]
        auc = sum(16 * (a + b) for a, b in zip(losses, losses[1:]))
        if not math.isclose(v["clean2000", "train_auc", m][s], auc, abs_tol=1e-12):
            raise ValueError("Inconsistent training AUC")
        v["clean2000", "train_auc", m][s] = auc
        corrupted = fmean(v["static50", c + "_accuracy_pp", m][s] for c in queue.CONTEXTS[1:])
        if not math.isclose(v["static50", "mean_corrupted_accuracy_pp", m][s], corrupted, abs_tol=1e-12):
            raise ValueError("Inconsistent mean over corruptions")
        v["static50", "mean_corrupted_accuracy_pp", m][s] = corrupted
    epochs = paper.read_csv(root / "clean/epochs.csv")
    index(epochs, "seed model epoch", "MNIST curves", product(SEEDS, matched.PAIR, range(1, 51)))
    for r in epochs:
        panel.curves[int(r["seed"]), r["model"], int(r["epoch"])] = {
            k: float(r[k]) for k in matched.CURVE_FIELDS}
    rows = paper.read_csv(root / "ablations/seed_metrics.csv")
    metrics = {k for stage, k, _ in panel.values if stage in ("static50", "fgsm50")}
    index(rows, "seed model metric", "MNIST controls",
          ((s, m, k) for m in SEVEN for s in (range(5) if m == SEVEN[-1] else SEEDS) for k in metrics))
    for r in rows:
        seed, model, metric = int(r["seed"]), r["model"], r["metric"]
        value = float(r["aligned_value"])
        if model in queue.PAIR:
            stage = "fgsm50" if metric.startswith("fgsm_") else "static50"
            if abs(value - panel.values[stage, metric, matched.MODELS[model]][seed]) > 1e-12:
                raise ValueError(f"Disagreeing shared observation: {model} {metric} seed {seed}")
        panel.obs.values[seed, model, metric] = value


def mnist(root, out, section, result):
    panel = local.Panel()
    stages = []
    if section != "returns":
        _static(root, panel)
        stages.extend(s for s in matched.STAGES if s not in local.SWITCHES)
    if section != "mnist-curves":
        _switching(root / "switching", panel)
        stages.extend(local.SWITCHES)
        result.update(switching_coupling=COUPLING, switching_runs=250, switching_evaluations=18750)
    panel.export(out, {stage: set(SEEDS) for stage in stages}, result)
    if section != "mnist-curves":
        base = root / "switching"
        compare(out / "switching_seed_metrics.csv", base / "seed_metrics.csv", "stage model seed")
        compare(out / "decomposition.csv", base / "decomposition.csv", "protocol metric comparator", subset=True)
        compare(out / "figure_06.csv", base / "figure_06.csv", "protocol panel metric")
    if section != "returns":
        compare(out / "s2/curves.csv", root / "clean/curves.csv", "series epoch")
        compare(out / "s2/paired_epoch50.csv", root / "clean/paired_epoch50.csv", "seed")
        compare(out / "passive_controls.csv", root / "ablations/passive_controls.csv", "metric")
        contrasts = paper.read_csv(out / "contrasts.csv")
        for study, names in (("clean", ("clean2000", "clean60000", "frozen50")),
                             ("fgsm", ("fgsm50",)), ("static_corruptions", ("static50",))):
            compare([r for r in contrasts if r["stage"] in names], root / study / "contrasts.csv",
                    "stage metric comparator")
    if section not in ("returns", "mnist-curves"):
        compare(out / "ablations_contrasts.csv", root / "ablations/contrasts.csv", "metric treatment comparator")


def replay(root, out):
    """Project the flat observation files into the replay analysis' per-arm layout."""
    arms = ("full_live", "donor_live", "self_replay", "donor_replay", "donor_gains_own_mask",
            "mean_gain_own_mask", "self_no_memory")
    budgets = ("short", "full")
    with TemporaryDirectory(prefix="astro-replay-") as tmp:
        base = Path(tmp)
        for file in ("metrics.csv", "fgsm.csv", "mismatch_ticks.csv"):
            groups = defaultdict(list)
            for record in paper.read_csv(root / file):
                budget = record.pop("budget")
                arm, seed = record.get("arm", "self_replay"), int(record["seed"])
                groups[budget, arm, seed].append(record)
            wanted = arms if file == "metrics.csv" else arms[2:] if file == "fgsm.csv" else ("self_replay",)
            expected = {(b, a, s + 1000 * (a == "donor_live"))
                        for b in (("full",) if file == "fgsm.csv" else budgets) for a in wanted for s in range(5)}
            if groups.keys() != expected:
                raise ValueError(f"Incomplete replay grid: {file}")
            for (budget, arm, seed), rows in groups.items():
                dest = base / budget / f"{arm}_{seed}"
                dest.mkdir(parents=True, exist_ok=True)
                if file == "metrics.csv":
                    index(rows, "epoch split", file,
                          product(range(4 if budget == "short" else 2), ("train", "test")))
                    if arm.endswith("_live"):
                        role = "donor" if arm == "donor_live" else "recipient"
                        shutil.copyfile(root / "schedules" / budget / f"{role}_{seed}.npz", dest / "schedule.npz")
                paper.write_csv(dest / file, rows, len(rows))
        for script in ("analysis", "describe_traces", "mismatch_stats", "fgsm_replay"):
            paper.run(TESTING / "training/replay" / f"{script}.py", base)
        paper.companion_table(base, "mnist-replay", out)
        for name, keys in {
            "endpoint_arm_means": "budget split metric arm",
            "endpoint_paired_differences": "budget split metric contrast recipient_seed",
            "endpoint_contrasts": "budget split metric contrast",
            "replay_identity": "budget recipient_seed", "observed_schedules": "budget seed layer_zero_based",
            "mismatch_spread": "budget seed measurement", "fgsm_summary": "comparator metric",
            "fgsm_differences": "seed arm metric",
        }.items():
            compare(base / "analysis" / f"{name}.csv", root / f"{name}.csv", keys)
        shutil.copytree(base / "analysis", out / "replay")


def depth(root, out):
    endpoints = mnist_depth.supplied_endpoints(root / "runs.csv")
    epochs = defaultdict(list)
    for row in paper.read_csv(root / "epochs.csv"):
        key = int(row["depth"]), int(row["seed"]), row["model"]
        epochs[key].append(row)
    if len(epochs) != 200 or sum(v is None for v in endpoints.values()) != 9:
        raise ValueError("Unexpected depth runs or divergences")
    for row in paper.read_csv(root / "runs.csv"):
        key = int(row["depth"]), int(row["seed"]), row["model"]
        records_for_run = epochs[key]
        n = 50 if row["outcome"] == "completed" else int(row["failure_epoch"]) - 1
        if [int(r["epoch"]) for r in records_for_run] != list(range(1, n + 1)):
            raise ValueError(f"Unexpected epoch grid for {key}")
        if row["outcome"] == "completed":
            for src, dst in (("test_acc", "test_acc"), ("test_ce", "test_loss")):
                if float(row[src]) != float(records_for_run[-1][dst]):
                    raise ValueError(f"Inconsistent epoch-50 result for {key}")
    mnist_depth.write_s9(out, endpoints, tuple(endpoints))
    if records.read_record(out / "mcnemar.json") != records.read_record(root / "mcnemar.json"):
        raise ValueError("McNemar test differs from the supplement")


def calibrations(root):
    """Check all pilot runs and derive the memory selection from test epochs."""
    for setting in ("unscaled", "attenuated"):
        xor_epochs(root / "xor/calibration" / setting, pilot=True)
    folder = root / "mnist/calibration"
    candidates = (1, 2, 4)
    epochs = index(paper.read_csv(folder / "epochs.csv"), "K seed epoch", "MNIST calibration",
                   product(candidates, (0,), range(1, 51)))
    rows = []
    for k in candidates:
        run = [epochs[str(k), "0", str(epoch)] for epoch in range(1, 51)]
        accuracy = [float(r["test_acc"]) for r in run]
        loss = [float(r["test_loss"]) for r in run]
        rows.append(dict(K=k, seed=0, final_test_acc=accuracy[-1], final_test_loss=loss[-1],
                         best_test_acc=max(accuracy), best_test_loss=min(loss)))
    compare(rows, folder / "selection.csv", "K seed")
    return max(rows, key=lambda row: row["final_test_acc"])["K"]


def diagnostics(root, out):
    confidence = root / "confidence"
    strata = ("both_correct", "both_wrong", "PC_wrong_Astro_correct", "PC_correct_Astro_wrong")
    groups = index(paper.read_csv(confidence / "attack_strata.csv"), "seed stratum",
                   "Attack strata", product(range(5), strata))
    for seed in range(5):
        if sum(int(groups[str(seed), name]["n_images"]) for name in strata) != 10000:
            raise ValueError(f"Incomplete attack strata for seed {seed}")
    weights = index(paper.read_csv(confidence / "effective_weights.csv"), "seed model",
                    "Effective weights", product(range(5), ("PC", "Astro-PC")))
    for key, row in weights.items():
        layers = row["per_layer"].split("|")
        if len(layers) != 5 or sum(map(int, layers)) != int(row["zero_effective_weights"]):
            raise ValueError(f"Inconsistent per-layer effective weights for {key}")
    for control, source, target in (("confidence", "confidence", "confidence_results"),
                                    ("pruning-control", "pruning", "pruning_results")):
        folder = root / source
        dest = out / target
        if local.controls(folder, dest, control) != list(range(5)):
            raise ValueError(f"Incomplete {control} panel")
        name, keys = ("summary.csv", "condition metric") if control == "confidence" else ("contrasts.csv", "metric")
        compare(dest / name, folder / name, keys)
    rows = paper.read_csv(root / "curvature.csv")
    index(rows, "seed method", "Curvature", product(range(5), matched.PAIR))
    paper.write_csv(out / "mnist_curvature.csv", rows, 10)


def xor_epochs(folder, *, distractors=False, pilot=False):
    keys = "seed steps variant"
    seeds, budgets, models, epochs = SEEDS, BUDGETS, VARIANTS, 160
    if distractors:
        seeds, budgets, epochs = range(12), (1, 50), 24
    elif pilot:
        seeds, budgets, models, epochs = range(10000, 10003), (1, 50), ("PC",), 80
    by_run = index(paper.read_csv(folder / "seed_metrics.csv"), keys, folder.name,
                   product(seeds, budgets, models))
    next_epoch = dict.fromkeys(by_run, 1)
    with (folder / ("epoch_metrics.csv" if distractors else "epochs.csv")).open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = row["seed"], row["steps"], row["variant"]
            e = int(row["epoch"])
            if next_epoch.get(key) != e or not distractors and int(row["updates"]) != e * 8:
                raise ValueError(f"Inconsistent XOR epoch for {key}")
            next_epoch[key] += 1
            if e == epochs:
                for k in (("train_ce", "train_acc", "test_ce", "test_acc") if distractors else ("train_ce", "train_acc")):
                    if float(row[k]) != float(by_run[key][k]):
                        raise ValueError(f"Inconsistent final XOR {k} for {key}")
    if set(next_epoch.values()) != {epochs + 1}:
        raise ValueError("Missing XOR epoch observations")


def gradient_records(source, dest):
    """Check individual updates and recompute within-run mismatch changes."""
    keys = set(product(SEEDS, BUDGETS))
    for name in ("gradient_drift", "mismatch_ticks"):
        last = dict.fromkeys(keys, 0)
        history = {}
        count = 0
        with (source / f"{name}.csv").open(encoding="utf-8") as stream, gzip.open(
                dest / f"{name}.csv.gz", "wt", encoding="utf-8", newline="") as output:
            reader = csv.DictReader(stream)
            writer = csv.DictWriter(output, reader.fieldnames)
            writer.writeheader()
            for row in reader:
                key = int(row["seed"]), int(row["steps"])
                update = int(row["update"])
                if key not in last or not last[key] < update <= 1280:
                    raise ValueError(f"Invalid {name} update {key} {update}")
                if name == "mismatch_ticks":
                    values = tuple(float(row[k]) for k in ("m1", "m2", "m3"))
                    if update != last[key] + 2 or not all(0 <= v <= 1 for v in values):
                        raise ValueError(f"Invalid tick for {key}")
                    if key in history:
                        change = max(abs(a - b) for a, b in zip(values, history[key]))
                        if abs(change - float(row["tick_change_inf"])) > 1e-12:
                            raise ValueError(f"Inconsistent tick change at {key} {update}")
                        row["tick_change_inf"] = change
                    elif row["tick_change_inf"]:
                        raise ValueError("First tick must have no change")
                    history[key] = values
                last[key] = update
                writer.writerow(row)
                count += 1
        if count != (96000 if name == "mismatch_ticks" else 189831) or not all(last.values()):
            raise ValueError(f"Incomplete {name} panel")


def xor_studies(root, out):
    sweep = out / "xor-sweep"
    source = root / "inference_sweep"
    gradients = root / "gradient_diagnostics"
    xor_epochs(source)
    sweep.mkdir()
    with TemporaryDirectory(prefix="astro-sweep-") as tmp:
        work = Path(tmp)
        for name in ("protocol.json", "seed_metrics.csv"):
            shutil.copyfile(source / name, work / name)
        gradient_records(gradients, work)
        paper.run(TESTING / "components/analyze_sweep.py", work)
        for name, original, keys in (
                ("gradient_seed_summary.csv", gradients, "steps seed"),
                ("group_summary.csv", source, "steps variant"),
                ("paired_contrasts.csv", source, "metric budget comparator")):
            compare(work / name, original / name, keys)
            shutil.copyfile(work / name, sweep / name)
    paper.xor_sweep_tables(sweep, out, set(SEEDS))
    source = root / "distractors"
    xor_epochs(source, distractors=True)
    with TemporaryDirectory(prefix="astro-distractors-") as tmp:
        work = Path(tmp)
        shutil.copyfile(source / "seed_metrics.csv", work / "seed_metrics.csv")
        paper.run(TESTING / "components/analyze.py", work)
        compare(work / "group_summary.csv", source / "group_summary.csv", "steps variant")
        paper.companion_table(work, "xor-distractors", out)
        (out / "xor-distractors").mkdir()
        for name in ("group_summary.csv", "contrasts.csv"):
            shutil.copyfile(work / name, out / "xor-distractors" / name)


def rebuild(root: Path, out: Path, section: str, result: dict):
    full = section == "paper"
    if section in ("paper", "matched25", "mnist-ablations", "mnist-curves", "returns"):
        mnist(root / "mnist", out, section, result)
    if full or section == "depth":
        depth(root / "mnist/depth", out)
        result["depth_runs"] = 200
        result["divergences"] = 9
    if full or section == "xor":
        dest = out / "xor" if full else out
        source = root / "xor/diagnostics"
        result["xor"] = xor.diagnostic(source, dest, sheet=True)
        for file in dest.glob("*.csv"):
            compare(file, source / file.name, "epoch" if file.stem in
                    ("learning", "hard_pruning_events_per_epoch") else "minibatch")
    if full or section == "xor-smoothing":
        dest = out / "s1" if full else out
        source = root / "xor/smoothing"
        result["s1"] = xor.smoothing(source, dest, sheet=True)
        compare(dest / "batch_gain_mean_rolling.csv", source / "mean_gain.csv", "minibatch")
    if full:
        result["selected_mnist_memory"] = calibrations(root)
        paper.illustrations(out)
        for file in (out / "figure3").glob("*.csv"):
            compare(file, root / "xor/diagnostics" / file.name, "t")
        diagnostics(root / "mnist/diagnostics", out)
        replay(root / "mnist/replay", out)
        xor_studies(root / "xor", out)
        result.update(xor_fits=1050, xor_distractor_fits=168, gradient_windows=189831,
                      mismatch_ticks=96000, replay_schedules=20)
    result["verified_tables"] = verify_tables(root, out)
    if full and set(result["verified_tables"]) != set(TABLE_KEYS):
        raise ValueError("Supplementary Data Sheet 1 requires all 16 original numerical tables")
