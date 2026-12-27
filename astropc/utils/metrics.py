from __future__ import annotations

import csv
import pickle
from pathlib import Path
from typing import Any


LAYER_DIAGNOSTIC_METRICS = {
    "astro_controller_state_values": "astro_state",
    "astro_controller_effective_gains": "effective_gain",
    "astro_controller_received_leak_layers": "received_leakage",
    "astro_controller_phago_permissive_layers": "phago_permissive_signal",
    "pc_G_rms_layers": "instantaneous_drive_rms",
    "pc_M_rms_layers": "memory_drive_rms",
    "dW_rms_layers": "unscaled_update_drive_rms",
    "weight_rms_layers": "weight_rms",
    "weight_fro_layers": "weight_fro",
    "applied_weight_delta_rms_layers": "applied_weight_delta_rms",
    "applied_weight_delta_fro_layers": "applied_weight_delta_fro",
    "relative_weight_delta_fro_layers": "relative_weight_delta_fro",
    "phago_num_newly_pruned_layers": "hard_pruned_events",
    "phago_num_candidates_layers": "pruning_candidates",
    "phago_num_selected_layers": "pruning_selected",
    "phago_alive_fraction_layers": "alive_fraction",
    "phago_hard_pruned_fraction_layers": "hard_pruned_fraction",
    "phago_mean_pruning_pressure_layers": "mean_pruning_pressure",
    "phago_max_pruning_pressure_layers": "max_pruning_pressure",
    "phago_mean_permissive_signal_layers": "permissive_signal",
}


# The switching stream and the diagnostic plots omit Frobenius columns.
LAYER_METRICS = {
    key: label for key, label in LAYER_DIAGNOSTIC_METRICS.items()
    if key not in ("weight_fro_layers", "applied_weight_delta_fro_layers", "relative_weight_delta_fro_layers")
}


def save_metrics_csv(metrics: list[dict[str, Any]], out_path: str | Path) -> None:
    """Save metric dictionaries to CSV."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not metrics:
        raise ValueError("No metrics to save.")

    fieldnames: list[str] = []
    seen: set[str] = set()
    for rec in metrics:
        for key in rec.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for rec in metrics:
            writer.writerow({key: rec.get(key, None) for key in fieldnames})


def save_metrics_pickle(obj: Any, out_path: str | Path) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(obj, f)


def compute_epoch_mean_dw(method_metrics: list[dict], epoch: int) -> float | None:
    epoch_recs = [rec for rec in method_metrics if int(rec.get("epoch", -1)) == epoch]
    if not epoch_recs:
        return None

    vals: list[float] = []
    for rec in epoch_recs:
        layers = rec.get("dW_rms_layers", None)
        if isinstance(layers, list):
            vals.extend(float(x) for x in layers)
            continue

        mean_value = rec.get("dW_rms_layers_mean", None)
        if isinstance(mean_value, (int, float)):
            vals.append(float(mean_value))

    if not vals:
        return None
    return sum(vals) / len(vals)
