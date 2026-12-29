"""Figures 3–5 and S1 from the numerical streams emitted by the trainers."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reproduction.experiments.records import digest, read_record, require

RATES = {"0p25": .25, "0p5": .5, "1": 1.}
PANELS = {
    "astro_state": ("astro_state_trajectories", "Controller state"),
    "effective_gain": ("effective_gain_trajectories", "Effective gain − 1"),
    "memory_drive_rms": ("memory_drive_rms_trajectories", "Filtered drive (RMS)"),
    "received_leakage": ("received_leakage_trajectories", "Received leakage"),
    "mean_pruning_pressure": ("mean_pruning_pressure_trajectories", "Mean pruning pressure"),
}
EVENTS = "hard_pruned_events"
STREAM = "diagnostics/layer_internal_diagnostics_stream.csv"
LAYERS = [1, 2, 3, 4]
EPOCHS = 50
BATCHES = 16
STATE_COUPLING = .5


def save(ax, out, stem, xlabel, ylabel):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, fontsize=9)
    fig = ax.figure
    fig.tight_layout()
    fig.savefig(out / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(out / f"{stem}.png", dpi=180)
    plt.close(fig)


def memory(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for name, grid, horizon in (
        ("fractional_memory_vary_rho_K2", [(2, r) for r in (.25, .5, .85, 1.25, 2, 4)], 9),
        ("fractional_memory_vary_K_rho085", [(k, .85) for k in (0, 1, 2, 4, 8)], 13),
    ):
        t = np.arange(horizon)
        step = (t >= 2).astype(float)
        _, ax = plt.subplots(figsize=(6, 4))
        ax.plot(t, step, "--", color=".3", label="Input")
        data = {"t": t, "step": step}
        for k, rho in grid:
            weights = np.arange(1, k + 2, dtype=float) ** -rho
            y = np.convolve(step, weights / weights.sum())[:horizon]
            data[f"K{k}_rho{rho:g}"] = y
            ax.plot(t, y, ".-", label=f"ρ = {rho:g}" if horizon == 9 else f"K = {k}")
        pd.DataFrame(data).to_csv(out / f"{name}.csv", index=False)
        save(ax, out, name, "Minibatch", "Memory response")


def check_config(run: Path, rate=None):
    smoothing = rate is not None
    cfg = read_record(run / "config.json")
    require(cfg, dataset="xor", seed=0, epochs=EPOCHS, train_size=1000, test_size=200,
            batch_size=64, xor_noise_std=.2, pc_infer_steps=50, pc_frac_memory_len=2,
            pc_frac_rho=.85, pc_frac_normalize=True, pc_lr_weights=.025 if smoothing else .075,
            astro_controller_enabled=True, astro_controller_update_period_steps=100,
            astro_controller_gain_scale=.5 if smoothing else .25, astro_controller_leak_enabled=True,
            astro_controller_state_coupling_enabled=True, astro_controller_state_smoothing=rate or .25,
            astro_controller_state_coupling_strength=STATE_COUPLING, phago_enabled=not smoothing)
    if cfg["hidden_dims"] not in (None, [16, 16, 16]):
        raise ValueError(f"Unexpected XOR architecture in {run}")


def stream(run: Path, rate=None, *, source=None):
    check_config(run, rate)
    smoothing = rate is not None
    frame = pd.read_csv(source or run / STREAM, float_precision="round_trip")
    metrics = ["effective_gain"] if smoothing else [*PANELS, EVENTS]
    if source is not None and source.name == "layer_stream.csv":
        metrics += ["phago_permissive_signal", "instantaneous_drive_rms", "unscaled_update_drive_rms",
                    "weight_rms", "applied_weight_delta_rms", "pruning_candidates", "pruning_selected",
                    "alive_fraction", "hard_pruned_fraction", "max_pruning_pressure", "permissive_signal"]
        if set(frame.metric) != set(metrics):
            raise ValueError(f"Unexpected XOR layer diagnostics in {run}")
    sub = frame[frame.metric.isin(metrics)]
    wide = sub.pivot(index=["epoch", "step"], columns=["metric", "layer"], values="value")
    expected = pd.MultiIndex.from_product([range(1, EPOCHS + 1), range(1, BATCHES + 1)])
    if (not wide.index.equals(expected) or set(wide.columns) != {(m, l) for m in metrics for l in LAYERS}
            or not np.isfinite(wide.to_numpy()).all()):
        raise ValueError(f"Incomplete or invalid XOR stream in {run}")
    wide.index = pd.RangeIndex(1, len(wide) + 1, name="minibatch")
    return wide


def removals(events):
    if (events < 0).any().any() or (events % 1 != 0).any().any():
        raise ValueError("Pruning counts must be nonnegative integers")
    by_epoch = events.groupby((events.index - 1) // BATCHES + 1).sum().astype(int)
    by_epoch.index.name = "epoch"
    by_epoch.columns = [f"layer_{i}" for i in LAYERS]
    by_epoch["total"] = by_epoch.sum(axis=1)
    return by_epoch


def check_reference(counts):
    expected = pd.DataFrame(0, index=range(1, 51), columns=[f"layer_{i}" for i in LAYERS])
    for epoch, values in {3: [0, 1, 2, 1], 4: [0, 1, 0, 0], 6: [1, 0, 0, 0], 8: [0, 1, 1, 0]}.items():
        expected.loc[epoch] = values
    expected["total"] = expected.sum(axis=1)
    if not expected.equals(counts):
        raise ValueError("Figure 5D differs from the reference by epoch or layer")


def diagnostic(run: Path, out: Path, *, sheet=False):
    metrics = run / ("learning.csv" if sheet else "metrics.csv")
    source = run / ("layer_stream.csv" if sheet else STREAM)
    scores = pd.read_csv(metrics, float_precision="round_trip")
    if (scores.epoch.tolist() != list(range(1, 51)) or not sheet and (not scores.seed.eq(0).all()
            or scores[["failed", "imputed_after_failure"]].any().any()
            or not scores.astro_controller_state_coupling_strength.eq(.5).all())
            or not np.isfinite(scores[["train_loss", "test_loss", "train_acc", "test_acc"]]).all().all()):
        raise ValueError(f"Expected 50 complete seed-0 XOR epochs in {metrics}")
    layer = stream(run, source=source)
    counts = removals(layer[EVENTS])
    if sheet:
        check_reference(counts)
    out.mkdir(parents=True, exist_ok=True)
    scores[["epoch", "train_acc", "test_acc", "train_loss", "test_loss"]].to_csv(out / "learning.csv", index=False)
    for field, name, label in (("acc", "accuracy", "Accuracy"), ("loss", "loss", "Cross-entropy")):
        _, ax = plt.subplots(figsize=(6, 4))
        for split in ("train", "test"):
            ax.plot(scores.epoch, scores[f"{split}_{field}"], label=split.title())
        save(ax, out, "xor_train_test_" + name, "Epoch", label)
    for metric, (name, label) in PANELS.items():
        values = layer[metric] - int(metric == "effective_gain")
        series = values.rolling(25, min_periods=1, center=True).mean()
        _, ax = plt.subplots(figsize=(6, 4))
        if metric == "mean_pruning_pressure":
            series = series.where(series > 0)
            ax.set_yscale("log")
        series.to_csv(out / f"{name}.csv")
        for i in LAYERS:
            ax.plot(series.index, series[i], label=f"Layer {i}")
        save(ax, out, name, "Minibatch", label)
    name = "hard_pruning_events_per_epoch"
    counts.to_csv(out / f"{name}.csv")
    _, ax = plt.subplots(figsize=(6, 4))
    bottom = np.zeros(len(counts))
    for i in LAYERS:
        values = counts[f"layer_{i}"]
        ax.bar(counts.index, values, bottom=bottom, label=f"Layer {i}")
        bottom += values
    ax.set_xlim(.5, 50.5)
    ax.yaxis.get_major_locator().set_params(integer=True)
    save(ax, out, name, "Epoch", "Weights removed")
    return dict(training_seed=0, test_seed=1, hidden=[16] * 3, epochs=50, coupling=STATE_COUPLING,
                metrics_sha256=digest(metrics), stream_sha256=digest(source),
                config_sha256=digest(run / "config.json"),
                origin="reference CPU metrics and GPU layers" if sheet else "same local training run")


def smoothing(root: Path, out: Path, *, sheet=False):
    table, hashes = {}, {}
    for key, rate in RATES.items():
        run = root / (f"rate_{key}" if sheet else f"smoothing_xor__lambda_a_{key}__seed0")
        source = run / ("gains.csv" if sheet else STREAM)
        gain = stream(run, rate, source=source)["effective_gain"].mean(axis=1)
        table[f"{rate:g}"] = gain.rolling(50, min_periods=10).mean()
        hashes[run.name] = dict(stream_sha256=digest(source), config_sha256=digest(run / "config.json"))
    out.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(table)
    data.to_csv(out / "batch_gain_mean_rolling.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    for key in data:
        ax.plot(data.index, data[key], label=rf"$\lambda_a = {key}$")
    ax.set(title="Controller gain across smoothing rates", xlabel="PC batch update",
           ylabel="Rolling mean gain")
    ax.grid(True, alpha=.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "batch_gain_mean_rolling.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "batch_gain_mean_rolling.png", dpi=180)
    plt.close(fig)
    return dict(training_seed=0, test_seed=1, coupling=STATE_COUPLING, runs=hashes)


def train_smoothing(out: Path):
    import torch
    from astropc.core.config import Config
    from astropc.core.training import main as train

    # The trainer writes config.json before checking for a completed run.
    # Check every existing rate before it can relabel a legacy 0.1 trace.
    runs = {f"smoothing_xor__lambda_a_{key}__seed0": rate for key, rate in RATES.items()}
    for name, rate in runs.items():
        run = out / name
        if run.exists():
            try:
                check_config(run, rate)
            except (OSError, ValueError, KeyError) as exc:
                raise ValueError(f"Incompatible run {run}: {exc}. Choose a fresh --output directory.") from exc

    torch.set_num_threads(1)
    for name, rate in runs.items():
        cfg = Config(dataset="xor", seed=0, device="cpu", num_workers=0, epochs=50, pc_log_drift_drives=False,
                     pc_frac_memory_len=2, pc_frac_rho=.85, pc_lr_weights=.025, phago_enabled=False,
                     astro_controller_gain_scale=.5, astro_controller_state_smoothing=rate,
                     astro_controller_state_coupling_enabled=True,
                     astro_controller_state_coupling_strength=STATE_COUPLING)
        train(cfg=cfg, run_name=name, output_root=str(out), save_run_plots=False)


if __name__ == "__main__":
    import sys

    train_smoothing(Path(sys.argv[1]))
