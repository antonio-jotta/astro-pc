"""Assemble the offline reading order from this report's staged outputs."""

from pathlib import Path

from jinja2 import Environment, StrictUndefined

from .paper import read_csv


LABELS = {
    "pc_K0": "PC", "pc_memory_K2": "PC with memory (K = 2)", "full_astro_pc": "Astro-PC",
    "passive_astro_pc": "Passive", "astro_gain_only": "Gain only",
    "astro_gain_state_coupling": "Gain + coupling", "astro_gain_state_coupling_leakage": "Gain + coupling + leakage",
    "clean2000": "2,000 images", "clean60000": "60,000 images", "frozen50": "Epoch 50",
    "switch60000": "60,000 images", "switch512": "512 images", "train_auc": "Train CE AUC",
    "train_ce": "Train CE", "test_ce": "Test CE", "test_acc": "Test accuracy",
    **{f"fgsm_ce_{e:03}": f"FGSM CE · ε = {e / 100:.2f}" for e in range(6)},
    **{f"fgsm_accuracy_{e:03}_pp": f"FGSM accuracy · ε = {e / 100:.2f}" for e in range(6)},
    **{f"{key}_{n}": f"{label} · {n} updates" for n in (96, 938)
       for key, label in (("train_ce", "Train CE"), ("test_ce", "Test CE"), ("test_acc", "Test accuracy"))},
}


def display(value: str) -> str:
    """Keep the original cell in the CSV and the HTML tooltip."""
    if not value:
        return "—"
    try:
        return format(float(value), ".6g")
    except ValueError:
        return LABELS.get(value, value.replace("_", " "))


HEADINGS = {
    "mean_astro": "Astro-PC", "mean_comparator": "Comparator mean", "delta": "Δ",
    "lo": "95% low", "hi": "95% high", "sample_sd": "Sample SD", "n": "n",
    "test_accuracy_pct": "Test accuracy (%)", "accuracy_pct_mean": "Accuracy (%)",
    "accuracy_pct_sd": "Accuracy SD", "ce_mean": "Mean CE", "ce_sd": "CE SD",
    "mean_difference": "Mean Δ", "mean_diff": "Mean Δ", "reference": "PC", "astro": "Astro-PC",
    "lower": "95% low", "upper": "95% high", "n_pairs": "Pairs", "ci95_low": "95% low", "ci95_high": "95% high", "ci95_lo": "95% low",
    "ci95_hi": "95% high", "n_positive": "Positive", "n_negative": "Negative", "sign_p": "Sign p",
    "r": "r", "holm_p": "Holm p", "mean_tick_q95": "Mean tick Q95",
}


def context_preview(folder: Path) -> None:
    """The paper exports Figure 6 as PDF only. Plot its paired intervals for browsers."""
    from matplotlib.figure import Figure
    from reproduction.paper.returns import PIXEL, VISITS

    rows = read_csv(folder / "figure_06.csv")
    points = {(r["protocol"], r["metric"]): r for r in rows}
    fig = Figure(figsize=(10, 4), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=(2, 3))
    panels = [
        (left, "A   Context returns", VISITS[:3], ("After prior\nvisit", "Before\nreturn", "After\nretraining")),
        (right, "B   Pixelated digits by block", [f"pixel_block_{b}" for b in PIXEL], PIXEL),
    ]
    for ax, title, metrics, labels in panels:
        ax.set_title(title, loc="left", fontweight="bold", color="#142f3e", pad=12)
        ax.set_xticks(range(len(labels)), labels)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dae3e5")
        ax.axhline(0, color="#516875", linewidth=1)
        for protocol, label, style, color, offset in (
            ("switch60000", "60,000 images", "o", "#006e68", -.12),
            ("switch512", "512 images", "s", "#a3471e", .12),
        ):
            series = [points[protocol, key] for key in metrics]
            x = [i + offset for i in range(len(series))]
            lo, mean, hi = ([float(r[k]) for r in series] for k in ("lo", "delta", "hi"))
            ax.vlines(x, lo, hi, color=color)
            ax.plot(x, mean, style, color=color, label=label)
        ax.margins(x=.12)
    left.set_ylabel("Accuracy difference (pp)")
    fig.legend(*right.get_legend_handles_labels(), frameon=False, loc="outside lower center", ncols=2)
    fig.savefig(folder / "context_windows.png", dpi=180)


def contents(folder: Path) -> list[dict]:
    items = []

    def figure(number, title, caption, *plots):
        panels = []
        for label, image, *data in plots:
            if not (folder / image).is_file():
                continue
            stem = image.rsplit(".", 1)[0]
            paths = [image, stem + ".pdf", data[0] if data else stem + ".csv"]
            files = [p for p in paths if (folder / p).is_file()]
            panels.append(dict(label=label, image=image, files=files))
        if panels:
            items.append(dict(kind="Figure", number=number, title=title, caption=caption, panels=panels))

    def table(number, title, caption, fields=""):
        suffix = "_" + number.lower() if number.startswith("S") else number
        name = f"table{suffix}.csv"
        if not (folder / name).is_file():
            return
        rows = read_csv(folder / name)
        if rows:
            keys = fields.split() or list(rows[0])
            columns = {k: HEADINGS.get(k, k.replace("_pct", " (%)").replace("_", " ").capitalize()) for k in keys}
            if "mean_comparator" in columns and len({row["comparator"] for row in rows}) == 1:
                columns["mean_comparator"] = rows[0]["comparator"]
                del columns["comparator"]
            items.append(dict(kind="Table", number=number, title=title, caption=caption,
                              csv=name, columns=columns, rows=rows))

    # Order of first appearance in the article, followed by the supplement.
    figure("1", "Tripartite synapse",
           "An astrocytic process senses activity at the synapse. Astro-PC uses this motif to regulate "
           "the strength of local plasticity while preserving the update direction.",
           ("Presynaptic neuron, postsynaptic neuron and astrocyte", "tripartite_synapse.jpg"))
    figure("2", "Astro-PC architecture", "Layerwise control of predictive-coding updates.",
           ("Network and local controller", "astro_pc-scheme.png"))
    figure("3", "Finite memory", "Response of the normalized power-law memory to a unit step.",
           ("Varying decay at K = 2", "figure3/fractional_memory_vary_rho_K2.png"),
           ("Varying memory length at ρ = 0.85", "figure3/fractional_memory_vary_K_rho085.png"))
    figure("4", "Controller dynamics", "Learning and layerwise regulation on noisy XOR.",
           ("Accuracy", "xor/xor_train_test_accuracy.png", "xor/learning.csv"),
           ("Cross-entropy", "xor/xor_train_test_loss.png", "xor/learning.csv"),
           ("Astrocyte state", "xor/astro_state_trajectories.png"),
           ("Effective gain minus one", "xor/effective_gain_trajectories.png"))
    figure("5", "Layer diagnostics", "Memory, coupling and structural refinement during XOR training.",
           ("Memory drive (RMS)", "xor/memory_drive_rms_trajectories.png"),
           ("Received leakage", "xor/received_leakage_trajectories.png"),
           ("Mean pruning pressure", "xor/mean_pruning_pressure_trajectories.png"),
           ("Hard pruning events", "xor/hard_pruning_events_per_epoch.png"))
    table("3", "Inference budget", "On weak-coordinate XOR, ‘Reached’ counts runs that crossed the learning target.")
    paired = "comparator n mean_comparator mean_astro delta lo hi"
    table("4", "Clean MNIST", "Frozen checkpoints. Accuracy is in percent and cross-entropy in nats per image.",
          "stage metric " + paired)
    table("5", "Learning rate and component contributions",
          "Clean MNIST after 96 updates. Means over 25 paired seeds. PC alone selected the second rate "
          "on a disjoint validation set. Training cross-entropy is in nats per image.",
          "model arm rate n_seeds test_accuracy_pct train_ce")
    table("6", "Open-loop controls", "Live minus replayed training cross-entropy, in nats per image before rescaling.",
          "budget contrast n_pairs mean_difference ci95_low ci95_high")
    table("7", "Image corruptions", "Clean and corrupted MNIST accuracy at epoch 50. Differences are in percentage points.",
          "metric " + paired)
    table("8", "FGSM cross-entropy", "Test cross-entropy in nats per image at epoch 50, by perturbation budget.",
          "metric " + paired)
    table("9", "Switching accuracy", "Final accuracy (%) across contexts after 15 blocks with 60,000 images.")
    table("10", "Context adaptation", "Paired accuracy, adaptation and forgetting in the two switching protocols.",
          "stage metric " + paired)
    figure("6", "Repeated visits", "Astro-PC minus PC in percentage points with paired 95% intervals.",
           ("Context returns and pixelation over three cycles", "context_windows.png", "figure_06.csv"))
    table("11", "Paired comparisons", "Astro-PC minus each comparator, with pointwise 95% paired intervals.",
          "metric " + paired)
    table("12", "Cumulative ablations", "MNIST outcomes as controller mechanisms are added, grouped by panel.")

    figure("S1", "Gain smoothing", "Effect of the astrocyte-state smoothing rate on gain dynamics.",
           ("Rolling mean gain", "s1/batch_gain_mean_rolling.png"))
    table("S1", "FGSM accuracy", "Test accuracy at epoch 50. Differences are in percentage points.", "metric " + paired)
    table("S2", "Context returns", "Paired measurements before and after a context returns.")
    contrasts = "budget metric comparator n mean_diff lower upper holm_p"
    table("S3", "XOR at 1–3 steps", "Restricted updates and training cross-entropy on weak-coordinate XOR.", contrasts)
    table("S4", "XOR at 5–50 steps", "Component contrasts at 5, 10 and 50 inference steps.", contrasts)
    table("S5", "XOR diagnostics", "Drift, descent and changes in mismatch by inference budget.")
    table("S6", "XOR with distractors", "Paired differences in final training cross-entropy with distractor inputs.")
    figure("S2", "MNIST learning curves", "Matched training and test measurements over 50 epochs on clean MNIST.",
           ("PC and Astro-PC accuracy and cross-entropy", "s2/clean_mnist_pc_astro_pc.png", "s2/curves.csv"))
    table("S9", "Network depth", "Epoch 50 statistics use pairs in which both models completed training.")
    table("S10", "Component effects at each learning rate",
          "Test accuracy differences in percentage points with pointwise 95% paired t intervals. "
          "Arm H, gain modulation without pruning at 0.075, was an exploratory follow-up.")
    return items


def write_index(folder: Path, result: dict) -> None:
    if (folder / "figure_06.csv").is_file():
        context_preview(folder)
    env = Environment(autoescape=True, undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    env.filters["display"] = display
    template = env.from_string(Path(__file__).with_suffix(".html").read_text(encoding="utf-8"))
    html = template.render(items=contents(folder), report=result)
    (folder / "index.html").write_text(html, encoding="utf-8", newline="\n")
