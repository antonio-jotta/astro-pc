"""Reproduce Supplementary Figure S3 and its paired epoch-50 training-loss estimate."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from scipy.stats import t

MODELS = ("PC", "Astro-PC")
SEEDS = tuple(range(25))
EPOCHS = tuple(range(1, 51))
METRICS = ("online_train_acc_pct", "online_train_ce", "test_acc_pct", "test_ce")


def read_csv(name):
    with (DATA / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize_curves():
    rows = read_csv("epocas.csv")
    expected = [(seed, epoch) for seed in SEEDS for epoch in EPOCHS]
    if len(rows) != len(MODELS) * len(expected):
        raise ValueError("Expected 50 epochs for each of 50 runs")
    curves = {}
    for model in MODELS:
        records = sorted((r for r in rows if r["model"] == model),
                         key=lambda r: (int(r["seed"]), int(r["epoch"])))
        if [(int(r["seed"]), int(r["epoch"])) for r in records] != expected:
            raise ValueError(f"Incomplete or duplicate seed/epoch records for {model}")
        cube = np.array([[float(r[k]) for k in METRICS] for r in records])
        if not np.isfinite(cube).all() or (cube < 0).any() or (cube[:, [0, 2]] > 100).any():
            raise ValueError(f"Invalid accuracy or cross-entropy for {model}")
        cube = cube.reshape(len(SEEDS), len(EPOCHS), len(METRICS))
        means, sds = cube.mean(axis=0), cube.std(axis=0, ddof=1)
        curve = []
        for i, epoch in enumerate(EPOCHS):
            point = {"series": model, "epoch": epoch, "n": len(SEEDS)}
            for j, key in enumerate(METRICS):
                point[key + "_mean"] = means[i, j]
                point[key + "_sd"] = sds[i, j]
            curve.append(point)
        curves[model] = curve
    return curves


def frozen_losses():
    rows = [r for r in read_csv("por_seed.csv")
            if r["stage"] == "frozen50" and r["metric"] == "train_ce"]
    losses = {(r["model"], int(r["seed"])): float(r["value"]) for r in rows}
    expected = {(model, seed) for model in MODELS for seed in SEEDS}
    if len(rows) != len(expected) or set(losses) != expected:
        raise ValueError("Expected one epoch-50 training loss per method and seed")
    values = np.array([[losses[model, seed] for seed in SEEDS] for model in MODELS])
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid frozen training loss")
    deltas = values[1] - values[0]
    pairs = [{"seed": seed, "pc_train_ce": pc, "astro_pc_train_ce": astro,
              "astro_minus_pc_train_ce": delta}
             for seed, pc, astro, delta in zip(SEEDS, values[0], values[1], deltas)]
    mean = deltas.mean()
    half_width = t.ppf(.975, len(SEEDS) - 1) * deltas.std(ddof=1) / np.sqrt(len(SEEDS))
    print(f"Frozen epoch-50 training CE (nats/image): PC {values[0].mean():.6f}, "
          f"Astro-PC {values[1].mean():.6f}.")
    print(f"Astro-PC minus PC {mean:+.6f} "
          f"(95% paired t CI {mean - half_width:+.6f} to {mean + half_width:+.6f}).")
    return pairs


def render(out, curves):
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.55), sharex=True)
    fig.subplots_adjust(left=.09, right=.982, bottom=.095, top=.865,
                        wspace=.36, hspace=.49)
    panels = (
        ("online_train_acc_pct", "(a)  Training accuracy", "Accuracy (%)",
         (85, 100), (85, 90, 95, 100)),
        ("online_train_ce", "(b)  Training cross-entropy", "Cross-entropy (nats/image)",
         (0, .55), (0, .1, .2, .3, .4, .5)),
        ("test_acc_pct", "(c)  Test accuracy", "Accuracy (%)",
         (90, 98), (90, 92, 94, 96, 98)),
        ("test_ce", "(d)  Test cross-entropy", "Cross-entropy (nats/image)",
         (.08, .34), (.10, .15, .20, .25, .30)),
    )
    legend = []
    for model, color, marker, linestyle, width, first_mark in (
        ("Astro-PC", "#246599", "o", "-", 1.65, 3),
        ("PC", "#BA591B", "s", (0, (5.4, 3.4)), 1.45, 8),
    ):
        rows = curves[model]
        legend.append(Line2D([], [], color=color, linestyle=linestyle, linewidth=width,
                             marker=marker, markersize=3.3, markerfacecolor="white",
                             markeredgewidth=.95, label=model))
        for ax, (key, *_) in zip(axes.flat, panels):
            avg = np.array([row[key + "_mean"] for row in rows])
            sd = np.array([row[key + "_sd"] for row in rows])
            ax.fill_between(EPOCHS, avg - sd, avg + sd, facecolor=color,
                            alpha=.17, linewidth=0, zorder=1)
            ax.plot(EPOCHS, avg, color=color, linestyle=linestyle, linewidth=width, zorder=2)
            # Stagger the symbols along the true curves where the two means coincide.
            ax.plot(EPOCHS, avg, color=color, linestyle="none", marker=marker,
                    markevery=(first_mark, 10), markersize=3.25, markerfacecolor="white",
                    markeredgewidth=.95, zorder=3)

    for ax, (key, title, ylabel, ylim, yticks) in zip(axes.flat, panels):
        ax.set(title=title, ylabel=ylabel, ylim=ylim, yticks=yticks,
               xlim=(0, 51), xticks=(1, 10, 20, 30, 40, 50))
        if key.endswith("_ce"):
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE4E7", linewidth=.55)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#7F8B94")
        ax.spines[["bottom", "left"]].set_linewidth(.65)
        ax.tick_params(length=2.8, width=.65, pad=3, color="#7F8B94", labelbottom=True)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.52, .995), ncol=2,
               frameon=False, handlelength=3, handletextpad=.6, columnspacing=2.2)

    name = out / "clean_mnist_pc_astro_pc"
    fig.savefig(name.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(name.with_suffix(".png"), dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("s3-output"), help="output directory")
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    DATA = args.data
    curves = summarize_curves()
    pairs = frozen_losses()
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "curves.csv", curves["PC"] + curves["Astro-PC"])
    write_csv(args.out / "paired_epoch50.csv", pairs)
    style = {"font.family": "DejaVu Sans", "font.size": 9.1, "axes.titlesize": 10.7,
             "axes.titlelocation": "left", "axes.titleweight": "semibold", "axes.titlepad": 8,
             "xtick.labelsize": 8.2, "ytick.labelsize": 8.2, "legend.fontsize": 8.6,
             "text.color": "#242A30", "axes.labelcolor": "#242A30", "pdf.fonttype": 42,
             "lines.scale_dashes": False}
    with plt.rc_context(style):
        render(args.out, curves)
