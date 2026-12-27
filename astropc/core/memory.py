"""Fractional drive histories and the shared power-law kernel."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch
import torch.nn as nn

from astropc.core.config import PCConfig


@dataclass
class FractionalLayerMemory:
    weight_history: deque
    bias_history: deque


@dataclass
class FractionalPlasticityState:
    kernel: torch.Tensor
    layers: list[FractionalLayerMemory]


def power_law_kernel(
    memory_len: int,
    rho: float,
    normalize: bool,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    ks = torch.arange(memory_len + 1, device=device, dtype=dtype)
    kernel = (ks + 1.0).pow(-rho)

    if normalize:
        kernel = kernel / kernel.sum().clamp_min(1e-12)

    return kernel


def _aggregate_fractional_history(
    history: deque,
    kernel: torch.Tensor,
) -> torch.Tensor:
    if len(history) == 0:
        raise ValueError("Empty fractional history.")

    coeffs = kernel[: len(history)]
    out = torch.zeros_like(history[0])

    for ck, item in zip(coeffs, history):
        out = out + ck * item

    return out


def initialize_fractional_plasticity_state(
    model: nn.Module,
    cfg: PCConfig,
) -> FractionalPlasticityState:
    ref_param = next(model.parameters())
    kernel = power_law_kernel(
        memory_len=cfg.frac_memory_len,
        rho=cfg.frac_rho,
        normalize=cfg.frac_normalize,
        device=ref_param.device,
        dtype=ref_param.dtype,
    )

    layers: list[FractionalLayerMemory] = []
    for _ in model.layers:
        layers.append(
            FractionalLayerMemory(
                weight_history=deque(maxlen=cfg.frac_memory_len + 1),
                bias_history=deque(maxlen=cfg.frac_memory_len + 1),
            )
        )

    return FractionalPlasticityState(kernel=kernel, layers=layers)


def _rms(x: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(x * x) + 1e-12).item())


def _safe_cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)

    denom = (a_flat.norm(p=2) * b_flat.norm(p=2)).clamp_min(1e-12)
    return float(torch.dot(a_flat, b_flat).item() / denom.item())


@torch.no_grad()
def aggregate_fractional_weight_drives(
    instantaneous_drives: dict,
    plasticity_state: FractionalPlasticityState,
) -> dict:
    """Aggregate local drives with fractional-memory state."""
    inst_weight_drives = instantaneous_drives["inst_weight_drives"]
    inst_bias_drives = instantaneous_drives["inst_bias_drives"]

    agg_weight_drives: list[torch.Tensor] = []
    agg_bias_drives: list[torch.Tensor] = []

    M_rms_layers: list[float] = []
    MG_ratio_layers: list[float] = []
    cos_GM_layers: list[float] = []
    mb_rms_layers: list[float] = []

    for layer_idx, (G_t, gb_t) in enumerate(zip(inst_weight_drives, inst_bias_drives)):
        layer_mem = plasticity_state.layers[layer_idx]

        layer_mem.weight_history.appendleft(G_t.detach().clone())
        layer_mem.bias_history.appendleft(gb_t.detach().clone())

        M_t = _aggregate_fractional_history(
            history=layer_mem.weight_history,
            kernel=plasticity_state.kernel,
        )
        mb_t = _aggregate_fractional_history(
            history=layer_mem.bias_history,
            kernel=plasticity_state.kernel,
        )

        G_rms = _rms(G_t)
        M_rms = _rms(M_t)
        ratio = M_rms / max(G_rms, 1e-12)
        cos_gm = _safe_cosine_similarity(G_t, M_t)

        agg_weight_drives.append(M_t)
        agg_bias_drives.append(mb_t)

        M_rms_layers.append(M_rms)
        MG_ratio_layers.append(ratio)
        cos_GM_layers.append(cos_gm)
        mb_rms_layers.append(_rms(mb_t))

    return {
        "base_weight_drives": agg_weight_drives,
        "base_bias_drives": agg_bias_drives,
        "pc_M_rms_layers": M_rms_layers,
        "pc_M_over_G_layers": MG_ratio_layers,
        "pc_cos_G_M_layers": cos_GM_layers,
        "pc_mb_rms_layers": mb_rms_layers,
    }
