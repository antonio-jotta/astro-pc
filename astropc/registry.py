"""Experiment names and defaults for the paper and supplement."""

import csv
from dataclasses import dataclass, replace

from reproduction.experiments import run_experiments as queue


ROOT = queue.ROOT
TESTING = queue.EXPERIMENTS_DIR / "testing"
VENDOR = TESTING / "training" / "vendor"
RAW = ROOT / "data" / "MNIST" / "raw"
RESULTS = ROOT / "results"
OUTPUT = queue.DEFAULT_OUTPUT
REPORT = RESULTS / "report"
QUEUES = ("mnist-experiments", "mnist-ablations")
PANEL = queue.PANEL
STAGES = {
    "clean2000": ("clean2000",),
    "clean60000": ("clean60000",),
    "mnist-clean": ("clean2000", "clean60000"),
    "mnist-static": ("static50",),
    "mnist-fgsm": ("fgsm50",),
    "frozen50": ("frozen50",),
    "mnist-switching": ("switch60000",),
    "mnist-switching-small": ("switch512",),
    "mnist-passive": ("static50", "fgsm50"),
}
MNIST_DEPTHS = (2, 4, 6, 8)
MNIST_DEPTH_SEEDS = PANEL
CONTROLS = ("curvature", "confidence", "pruning-control")
MEASUREMENT_REPORTS = ("matched25", "returns", "mnist-curves")
SEVEN = ("pc_K0", *queue.ABLATIONS, "full_astro_pc", "passive_astro_pc")
COMPANION = {
    "xor", "xor-smoothing", "xor-calibration", "xor-sweep", "xor-distractors",
    "mnist-replay", "replay-traces", "replay-fgsm", *CONTROLS,
}


@dataclass(frozen=True)
class Experiment:
    name: str
    code: str
    category: str
    description: str
    implementation: str
    config: str
    seeds: str
    models: str
    dependencies: str
    outputs: str
    hardware: str
    selectable: tuple[int, ...] = ()
    variants: tuple[str, ...] = ()
    defaults: tuple[str, ...] = ()
    members: tuple[str, ...] = ()


def inventory_entry(row: dict[str, str]) -> Experiment:
    category, title = row["Experiment"][1:].split("] ", 1)
    code, label = title.split(" ", 1)
    name = row["Command"].split()[-1]
    hardware = "CPU"
    selectable = ()
    variants = defaults = ()
    if name in QUEUES:
        hardware, selectable = "CUDA + CPU (CUDA preflight required)", PANEL
        if name == "mnist-ablations":
            variants = defaults = queue.ABLATIONS
    elif name in STAGES:
        stage = STAGES[name][0]
        selectable = PANEL
        defaults = queue.models_for(stage, None)
        if stage in ("static50", "switch60000", "fgsm50"):
            variants = SEVEN
            hardware = "CUDA" if stage == "fgsm50" else "Reference device: CUDA (Config supports CUDA or CPU)"
    elif name == "depth":
        hardware, selectable = "CPU or CUDA", MNIST_DEPTH_SEEDS
        variants = defaults = queue.PAIR
    elif name == "xor-sweep":
        selectable = PANEL
    elif name == "xor":
        selectable = (0,)
    elif name in (*CONTROLS, "mnist-replay"):
        selectable = PANEL[:5]
        if name == "pruning-control":
            hardware = "CPU, fork (Linux/WSL)"
    implementation = row["Current entry point"]
    dependencies = row["Dependencies"]
    outputs = row["Outputs"]
    if name in STAGES or name in QUEUES:
        implementation = "MNIST training and evaluation (vendor 2db791e)"
    return Experiment(name, code, category, f"{label} ({row['Scientific purpose']})",
                      implementation, row["Configuration"], row["Seeds"],
                      row["Models"], dependencies, outputs, hardware,
                      selectable, variants, defaults)


def load_registry() -> dict[str, Experiment]:
    with (ROOT / "docs" / "EXPERIMENT_INVENTORY.csv").open(encoding="utf-8-sig", newline="") as stream:
        entries = [inventory_entry(row) for row in csv.DictReader(stream)]
    registry = {entry.name: entry for entry in entries}
    if len(registry) != len(entries):
        raise ValueError("Duplicate names in the experiment catalogue.")
    registry["mnist-experiments"] = replace(
        registry["mnist-experiments"], models=f"{', '.join(queue.PAIR)} plus passive_astro_pc for switching",
        outputs="tasks/, archives/ (one ZIP per accepted task), progress.txt, environment.json")
    registry["mnist-ablations"] = replace(
        registry["mnist-ablations"], dependencies="Vendor 2db791e, CUDA, static50 before fgsm50",
        models=", ".join(queue.ABLATIONS))
    registry["mnist-passive"] = replace(
        registry["mnist-static"], name="mnist-passive", code="M03+M04",
        description="Passive MNIST control (static training and FGSM)",
        config="60k/10k, K2, passive_slow_gain, coupling 0.5, 50 epochs followed by FGSM 0:0.01:0.05",
        models="passive_astro_pc", defaults=("passive_astro_pc",), variants=(), selectable=PANEL[:5], seeds="0–4",
        hardware="CUDA", dependencies="static50 followed by fgsm50 per seed, no switching",
        outputs="static50/ and fgsm50/ under mnist-passive/")
    registry["mnist-clean"] = replace(
        registry["clean2000"], name="mnist-clean", code="M01+M02",
        description="Clean MNIST learning with 2,000 and 60,000 images", seeds="0–24",
        config="200 per class × 3 epochs, 60k × 1 epoch with FGSM at 0.05 and saved weights",
        outputs="metrics.csv and protocol.json per budget and seed, plus weights/ for clean60000")
    paper = (
        "xor", "xor-smoothing", "xor-calibration", "xor-sweep", "xor-distractors",
        "clean2000", "clean60000", "mnist-step-size", *CONTROLS, "mnist-replay",
        "mnist-static", "mnist-fgsm", "frozen50", "mnist-switching", "mnist-switching-small",
        "mnist-ablations", "mnist-passive", "depth",
    )
    registry["paper"] = Experiment(
        "paper", "group", "Group", "Paper and supplement", "Run protocols in dependency order",
        "Full panel for each protocol", "Per protocol", "Per protocol", ", ".join(paper),
        "Measurements, figures, tables and report/index.html", "CPU and CUDA", members=paper)
    return registry


REGISTRY = load_registry()
