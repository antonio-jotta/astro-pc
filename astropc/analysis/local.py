"""Read measurements from the selected local training directory."""

from collections import defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from statistics import fmean, stdev
import math
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
from scipy.stats import t

from astropc import mnist_depth as depth
from astropc.registry import PANEL, SEVEN, STAGES
from reproduction.experiments import records, run_experiments as queue
from reproduction.experiments.switch_protocol import COUPLING, TEST_NOISE_RULE, small_protocol
from reproduction.paper import ablations, matched, returns
from . import mnist_depth, paper

SWITCHES = ("switch60000", "switch512")
STUDIES = {"returns": SWITCHES, "mnist-curves": ("static50",), "mnist-ablations": tuple(ablations.STAGES)}
LABELS = matched.MODELS


def attempt_at(root, stage, seed, variant=None):
    """Standalone and accepted queue layouts. Never count an imported task twice."""
    key = queue.key(stage, seed, variant)
    direct = root / stage / f"seed-{seed}"
    if variant:
        base = root.parent if root.name == "ablations" else root
        direct = base / variant / stage / f"seed-{seed}"
    accepted = queue.accepted_attempt(root, key)
    if direct.is_dir():
        if accepted and accepted != direct:
            for file in queue.results(stage, seed, accepted, variant):
                if records.digest(file) != records.digest(direct / file.relative_to(accepted)):
                    raise ValueError(f"Different records for {key}")
        return direct
    return accepted


class Panel:
    def __init__(self):
        self.values = defaultdict(dict)
        self.curves = {}
        self.visits = defaultdict(dict)
        self.switching = []
        self.sources = {}
        self.obs = ablations.Observations()

    def put(self, stage, metric, model, seed, value):
        target = self.values[stage, metric, model]
        if seed in target or not math.isfinite(value):
            raise ValueError(f"Duplicate or invalid {stage} {metric} {model} seed {seed}")
        target[seed] = value

    def ingest(self, attempt: Path, stage, seed, models, *, control=False, recorded_models=None):
        data = attempt / "data"
        device = records.read_record(data / "protocol.json")["device"] if stage.startswith("clean") else "cpu"
        # Validate the entire recorded grid, even for reports using only the three comparators.
        files = queue.results(stage, seed, attempt, models=recorded_models or models, device=device)
        for path in files:
            self.sources[str(path.resolve())] = records.digest(path)
        if stage in ("fgsm50", "frozen50"):
            static = attempt.parents[1] / "static50" / attempt.name / "data"
            if static.is_dir():
                records.check_clean_pair(static, files[0], stage, seed, models)
                if (attempt / "evaluation.json").exists():
                    queue.Evaluation(stage, seed, models, static, attempt).verify()
        rows = paper.read_csv(files[0])
        if stage.startswith("clean"):
            matched.clean(stage, rows, [seed], self.put, self.values)
            return
        if stage == "frozen50":
            for row in rows:
                model = LABELS[row["run"].split("__seed")[0]]
                for metric, field, scale in (("ce", "frozen_ce", 1), ("acc", "accuracy", 100)):
                    self.put(stage, row["split"] + "_" + metric, model, seed, scale * float(row[field]))
            return
        self.ingest_models(stage, seed, models, rows, data, control)

    def ingest_models(self, stage, seed, models, rows, data=None, control=False):
        for model in models:
            block = [row for row in rows if row["model_name"] == model]
            if stage in ablations.STAGES:
                ablations._ingest(self.obs, stage, block, [seed], (model,))
            if stage in SWITCHES:
                values = matched.context_endpoints(block)
                grid = {(seed, model, int(r["block_index"])-1, r["eval_context"]): 100 * float(r["test_acc"])
                        for r in block}
                visits = returns.endpoints(grid, seed, model, values)
                self.switching.append(dict(stage=stage, model=model, seed=seed, **visits))
                if model in LABELS:
                    self.visits[stage][seed, LABELS[model]] = visits
            if model not in LABELS or control:
                continue
            label = LABELS[model]
            if stage == "static50":
                values = matched.static_endpoints(block)
                path = data / "runs" / f"{model}__seed{seed}" / "metrics.csv"
                for r in paper.read_csv(path):
                    self.curves[seed, label, int(r["epoch"])] = dict(
                        online_train_ce=float(r["train_loss"]), online_train_acc_pct=100 * float(r["train_acc"]),
                        test_ce=float(r["test_loss"]), test_acc_pct=100 * float(r["test_acc"]))
            elif stage == "fgsm50":
                values = matched.fgsm_endpoints(block)
            for metric, value in values.items():
                self.put(stage, metric, label, seed, value)

    def export(self, out, coverage, result):
        def save(file, rows):
            if rows:
                paper.write_csv(out / file, rows, len(rows))

        save("sources.csv", [dict(file=p, sha256=v) for p, v in sorted(self.sources.items())])
        save("per_seed.csv", [dict(stage=stage, metric=k, model=m, seed=s, value=v)
                              for (stage, k, m), d in sorted(self.values.items()) for s, v in sorted(d.items())])
        save("epochs.csv", [dict(seed=s, model=m, epoch=e, **row)
                           for (s, m, e), row in sorted(self.curves.items())])
        # Each stage has its own complete pairs. Only pool Holm families for the same cohort.
        cohorts = defaultdict(dict)
        for key, values in self.values.items():
            cohorts[tuple(sorted(coverage[key[0]]))][key] = values
        estimates = {}
        for seeds, values in cohorts.items():
            if len(seeds) >= 2:
                estimates.update(matched.calculate(values, {len(seeds): seeds}))
        if estimates:
            save("contrasts.csv", list(estimates.values()))
            if all(set(coverage.get(stage, ())) == set(PANEL) for stage in ("static50", "fgsm50", "switch60000")):
                aligned = matched.table10(estimates)
                if len(aligned) == 9:
                    save("table10.csv", aligned)
            paper.matched_tables(out, partial=True)
        if self.curves and set(coverage.get("static50", ())) == set(PANEL):
            paper.paired_curves(out)
            summary = []
            for epoch in range(1, 51):
                for k in matched.CURVE_FIELDS:
                    a, b = [np.array([self.curves[s, m, epoch][k] for s in PANEL]) for m in (matched.AST, matched.PC)]
                    summary.append(dict(epoch=epoch, metric=k, n=25, **matched.summarize(a, b, False)))
            save("curve_summary.csv", summary)
        save("switching_seed_metrics.csv", sorted(
            self.switching, key=lambda row: (SWITCHES.index(row["stage"]), row["seed"], row["model"])))
        last = [f"final_{c}_accuracy_pp" for c in returns.CONTEXTS]
        summary = []
        for model in queue.THREE:
            selected = [r for r in self.switching if r["stage"] == "switch60000" and r["model"] == model]
            if len(selected) >= 2:
                for k in (*last, "final_mean_accuracy_pp", "final_worst_accuracy_pp"):
                    values = [row[k] for row in selected]
                    summary.append(dict(model=model, metric=k, n=len(values), mean=fmean(values),
                                        sample_sd=stdev(values)))
        save("table8.csv", summary)
        observations, rows, complete = [], [], []
        for stage in SWITCHES:
            if stage not in self.visits:
                continue
            vals = self.visits[stage]
            observations.extend(dict(protocol=stage, seed=s, model=m, **v) for (s, m), v in sorted(vals.items()))
            seeds = sorted(coverage[stage])
            if len(seeds) < 2:
                continue
            for comparator in (matched.PC, matched.PAS):
                if all((s, m) in vals for m in (matched.AST, comparator) for s in seeds):
                    critical = t.ppf(.975, len(seeds) - 1)
                    rows.extend(returns.paired(stage, vals, seeds, comparator, k, critical)
                                for k in vals[seeds[0], comparator])
                    if comparator == matched.PC and tuple(seeds) == PANEL:
                        complete.append(stage)
        save("decomposition_per_seed.csv", observations)
        save("decomposition.csv", rows)
        if complete:
            paper.return_table(out, complete)
            if set(complete) == set(SWITCHES):
                points = [dict(panel="A" if r["metric"] in returns.VISITS[:3] else "B",
                               **{k: v for k, v in r.items() if k not in ("positive", "negative")})
                          for r in rows if r["comparator"] == matched.PC
                          and r["metric"] in (*returns.VISITS[:3], *(f"pixel_block_{b}" for b in returns.PIXEL))]
                paper.write_csv(out / "figure_06.csv", points, 24)
                paper.run(paper.PAPER / "context_figure.py", cwd=out)
        if self.obs.values:
            paper.passive_comparisons(self.obs, out)
            save("ablations_per_seed.csv", self.obs.per_seed())
            if all((s, model, metric) in self.obs.values for _, models, metrics in ablations.PANELS
                   for model in models for metric in metrics for s in PANEL):
                save("table11.csv", self.obs.table11())
                save("ablations_contrasts.csv", ablations.contrasts(self.obs))
        result["completed_seeds"] = {k: sorted(v) for k, v in coverage.items()}


def depth_report(root, out, result):
    jobs = depth.grid(depth.DEPTHS, depth.SEEDS, depth.MODELS)
    args = SimpleNamespace(input=None, report=True, resume=False, repeat_diverged=False)
    selection = depth.inspect(root, jobs, args)
    if selection.errors:
        raise ValueError("; ".join(selection.errors))
    finished = selection.curves.keys() | selection.diverged.keys()
    if len(finished) < len(jobs):
        result["missing"]["depth"] = [j.key for j in jobs if j not in finished] if finished else "all 200 outcomes"
    if finished:
        dest = out / "depth"
        dest.mkdir()
        mnist_depth.report(dest, selection, jobs)
        for file in ("table_s9.csv", "mcnemar.json"):
            shutil.copyfile(dest / file, out / file)
        result["depth_sources"] = {j.key: c.proof["source"] for j, c in selection.curves.items()}


def switching_export(root, panel):
    """Read one consolidated export, never merge it with other switching runs."""
    sources = [root / name for name in ("all25.csv", "evaluations.csv") if (root / name).is_file()]
    if not sources:
        return None
    if len(sources) != 1:
        raise ValueError("Select one consolidated switching export in a separate input directory")
    path = sources[0]
    metadata = root / "protocol.json"
    if not metadata.is_file():
        raise ValueError(f"Unverified switching export: missing {metadata}. Use the original run folders "
                         "or --measurements for Supplementary Data Sheet 1.")
    raw = path.read_bytes()
    proof = metadata.read_bytes()
    protocol = json.loads(proof)
    digest = sha256(raw).hexdigest()
    records.require(protocol, evaluations_sha256=digest)
    rows = list(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))
    check_switching_noise(protocol, {row["stage"] for row in rows})
    groups = switching_rows(rows)
    panel.sources[str(path.resolve())] = digest
    panel.sources[str(metadata.resolve())] = sha256(proof).hexdigest()
    return groups


def check_switching_noise(protocol, stages):
    if "switch60000" in stages:
        records.require(protocol.get("switch60000", {}), noise_train="seed + 34000 + position",
                        noise_test=TEST_NOISE_RULE)
    if "switch512" in stages:
        small = small_protocol()
        records.require(protocol.get("switch512", {}), **{
            "noise_" + split: f"{small[split + '_selection_seed']} + 34000 + position"
            for split in ("train", "test")})


def switching_rows(rows):
    """Check individual records and each complete grid after checking the source protocol."""
    if not rows:
        raise ValueError("Empty switching export")
    groups = defaultdict(list)
    for row in rows:
        stage, seed, model = row["stage"], int(row["seed"]), row["model_name"]
        allowed = (*queue.THREE, *queue.ABLATIONS) if stage == "switch60000" else queue.THREE
        if stage not in SWITCHES or seed not in PANEL or model not in allowed:
            raise ValueError(f"Unexpected switching record: {stage}, {seed}, {model}")
        enabled = records.reference_config(model, stage)["astro_controller_state_coupling_enabled"]
        if row["coupling"] != (str(COUPLING) if enabled else "off"):
            raise ValueError(f"Incompatible switching coupling: {stage}, {seed}, {model}")
        n = 10000 if stage == "switch60000" else 1000
        acc, loss = float(row["test_acc"]), float(row["test_loss"])
        if (not math.isfinite(loss) or loss < 0 or not 0 <= acc <= 1
                or abs(n * acc - round(n * acc)) > 1e-8):
            raise ValueError(f"Invalid switching measurement: {stage}, {seed}, {model}")
        groups[stage, seed, model].append(row)
    for key, block in groups.items():
        try:
            matched.context_endpoints(block)
        except ValueError as exc:
            raise ValueError(f"Invalid switching grid for {key}: {exc}") from exc
    return groups


def from_export(groups, panel, attempt, stage, seed, models, missing):
    if attempt:
        raise ValueError(f"Multiple switching sources for {stage} seed {seed}")
    absent = [model for model in models if (stage, seed, model) not in groups]
    if absent:
        missing.setdefault(f"{stage} missing models by seed", {}).setdefault(seed, []).extend(absent)
        return False
    rows = [r for m in models for r in groups[stage, seed, m]]
    panel.ingest_models(stage, seed, models, rows)
    return True


def analyze(root, out, section, result, seeds, models):
    missing = result["missing"]
    panel = Panel()
    passive = section == "mnist-passive"
    stages = STAGES.get(section, STUDIES.get(section, matched.STAGES))
    expected = PANEL[:5] if passive else PANEL
    selected = tuple(seeds) or expected
    if not set(selected) <= set(expected):
        raise ValueError(f"Requested seeds outside {section} protocol: {selected}")
    if passive and (root / "mnist-passive").is_dir():
        root = root / "mnist-passive"
    if section == "mnist-ablations" and root.name == "ablations":
        root = root.parent
    include_ablations = section in ("paper", "mnist-ablations")
    variants = tuple(models) or queue.ABLATIONS
    joint_seeds = set()
    coverage = {stage: set() for stage in stages}
    exported = None
    if set(stages).intersection(SWITCHES):
        exported = switching_export(root, panel)
        result["switching_coupling"] = COUPLING
    for stage in stages:
        defaults = ("passive_astro_pc",) if passive else queue.models_for(stage, None)
        requested = tuple(models) if models and section != "mnist-ablations" else defaults
        for seed in selected:
            attempt = attempt_at(root, stage, seed)
            if exported is not None and stage in SWITCHES:
                if from_export(exported, panel, attempt, stage, seed, requested, missing):
                    coverage[stage].add(seed)
                continue
            if not attempt:
                continue
            try:
                recorded = None
                wanted = requested
                if stage == "switch60000":
                    # A standalone --variants all run stores seven models in one seed directory.
                    manifest = records.read_record(attempt / "data/context_manifest.json")
                    names = manifest.get("selected_variants", [])
                    if isinstance(names, list) and len(names) == len(SEVEN) and set(names) == set(SEVEN):
                        recorded = tuple(names)
                        if include_ablations:
                            wanted = (*requested, *variants)
                panel.ingest(attempt, stage, seed, wanted, control=passive, recorded_models=recorded)
                if recorded:
                    joint_seeds.add(seed)
            except FileNotFoundError as e:
                missing[f"{stage} seed {seed}"] = str(e.filename)
                continue
            except ValueError as e:
                raise ValueError(f"{stage}, seed {seed}, models {requested}: {e}") from e
            coverage[stage].add(seed)
        absent = sorted(set(expected) - coverage[stage])
        if absent:
            missing[stage] = dict(seeds=absent, models=list(requested))
        if set(defaults) - set(requested):
            missing[stage + " models"] = sorted(set(defaults) - set(requested))
    if include_ablations:
        if models and set(models) != set(queue.ABLATIONS):
            missing["ablation variants"] = sorted(set(queue.ABLATIONS) - set(models))
        for variant in variants:
            for stage in ablations.STAGES:
                absent = set(PANEL)
                for seed in selected:
                    attempt = attempt_at(root / "ablations", stage, seed, variant)
                    if stage == "switch60000" and seed in joint_seeds:
                        if attempt:
                            raise ValueError(f"Multiple switching sources for {variant} seed {seed}")
                        absent.remove(seed)
                    elif exported is not None and stage in SWITCHES:
                        if from_export(exported, panel, attempt, stage, seed, (variant,), missing):
                            absent.remove(seed)
                    elif attempt:
                        panel.ingest(attempt, stage, seed, (variant,))
                        absent.remove(seed)
                if absent:
                    missing[f"{stage} {variant}"] = sorted(absent)
        for stage in ("static50", "fgsm50"):
            for seed in PANEL[:5]:
                attempt = attempt_at(root / "mnist-passive", stage, seed)
                if attempt:
                    panel.ingest(attempt, stage, seed, ("passive_astro_pc",), control=True)
                else:
                    missing.setdefault(f"{stage} passive", []).append(seed)
    panel.export(out, coverage, result)
    if section == "paper":
        depth_report(root / "depth", out, result)
        for name, dest in (("curvature", out), ("confidence", out / "confidence_results"),
                           ("pruning-control", out / "pruning_results")):
            seeds = controls(root / name, dest, name)
            if set(seeds) != set(range(5)):
                missing[name] = sorted(set(range(5)) - set(seeds))


def controls(folder, dest, control):
    """Recompute five-seed controls from per-seed observations, ignoring saved summaries."""
    from statistics import mean
    from reproduction.experiments.testing.statistics.paired_analysis import paired_stats, holm

    source = {"confidence": "scores.csv", "pruning-control": "seeds.csv", "curvature": "mnist_curvature.csv"}[control]
    if not (folder / source).is_file():
        return []
    rows = paper.read_csv(folder / source)
    seeds = sorted({int(row["seed"]) for row in rows})
    if not seeds or not set(seeds) <= set(range(5)):
        raise ValueError(f"{control}: expected seeds from 0–4")
    dest.mkdir(exist_ok=True)
    shutil.copyfile(folder / source, dest / source)
    pruning = control == "pruning-control"
    arms = ("full_astro_pc", "full_without_pruning") if pruning else ("Astro-PC", "PC")
    domains = ("clean", "gaussian_noise", "motion_blur", "brightness", "pixelation")
    conditions = (*domains, "fgsm_own", "fgsm_transfer") if control == "confidence" else ("",)
    indexed = {(int(r["seed"]), r.get("model", r.get("method")), r.get("condition", "")): r for r in rows}
    expected = {(seed, arm, c) for seed in seeds for arm in arms for c in conditions}
    if set(indexed) != expected or len(rows) != len(expected):
        raise ValueError(f"{control}: duplicate or missing records {sorted(expected - indexed.keys())}")
    if control == "curvature" or len(seeds) == 1:
        return seeds
    if not pruning:
        for name in ("attack_strata.csv", "effective_weights.csv", "protocol.json"):
            if (folder / name).is_file():
                shutil.copyfile(folder / name, dest / name)
    groups = {c: (c,) for c in conditions}
    if not pruning:
        groups.update(three_nonpixel_corruptions=domains[1:4], four_corruptions=domains[1:])
    summary = []
    for condition, wanted in groups.items():
        for metric in rows[0]:
            if metric in ("seed", "model", "condition", "n"):
                continue
            a, b = [[mean(float(indexed[s, arm, c][metric]) for c in wanted) for s in seeds] for arm in arms]
            if not all(map(math.isfinite, a + b)):
                raise ValueError(f"{control}: non-finite {metric}")
            row = (dict(metric=metric, full=mean(a), without_pruning=mean(b)) if pruning else
                   dict(condition=condition, metric=metric, pc_mean=mean(b), full_mean=mean(a)))
            row.update(paired_stats([x-y for x, y in zip(a, b)], None))
            summary.append(row)
    for row, adjusted in zip(summary, holm([r["p_sign_flip"] for r in summary])):
        row["p_sign_flip_holm" if pruning else "p_sign_flip_holm_all_readouts"] = adjusted
    paper.write_csv(dest / ("contrasts.csv" if pruning else "summary.csv"), summary, len(summary))
    return seeds
