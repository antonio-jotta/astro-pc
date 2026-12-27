"""Open-loop replay of recorded gains and mask changes on a recipient PC run."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor"))
from astro_phagocytosis import get_effective_weight
from controller import (apply_astro_controller_gain_modulation_to_weight_updates,
                        extract_local_layer_signals_for_controller)
from pc import (
    PCTrainState, _phi, _phi_prime_from_v, compute_pc_fractional_weight_drives,
    compute_pc_output_target,
)


@torch.no_grad()
def infer_replay_states(model, x_init, output_target, cfg):
    """Pinned PC inference with identical updates and no intermediate diagnostic reductions."""
    states = [v.detach().clone() for v in x_init]
    states[-1] = output_target.detach()
    weights = [get_effective_weight(model, i) for i in range(len(model.layers))]
    biases = [layer.bias for layer in model.layers]
    last = len(weights) - 1
    # The input and all weights/masks are fixed throughout inference.
    input_affine = states[0] @ weights[0].t() + biases[0]
    for step in range(cfg.infer_steps + 1):
        affine = [input_affine]
        affine.extend(states[i] @ weights[i].t() + biases[i] for i in range(1, len(weights)))
        predicted = [_phi(v, cfg.activation_function) for v in affine[:-1]] + [affine[-1]]
        errors = [None] + [states[i + 1] - prediction for i, prediction in enumerate(predicted)]
        if step == cfg.infer_steps:
            return states, errors
        # Upstream computes all residuals before updating the first hidden state.
        # The upper-layer preactivation for each derivative is also pre-update.
        for hidden in range(1, len(weights)):
            upper = errors[hidden + 1]
            if hidden != last:
                derivative = _phi_prime_from_v(affine[hidden], cfg.activation_function)
                upper = upper * derivative
            delta = -errors[hidden] + upper @ weights[hidden]
            states[hidden] = states[hidden] + cfg.state_lr * delta
    raise AssertionError("Missing final inference state")


@torch.no_grad()
def replay_step(model, x, y, pc_config, pc_state, gains_vector, deaths, endogenous=False, gates=None, mismatch_out=None):
    """Apply one PC update; return updated PCTrainState.

    gains_vector contains one effective gain per linear layer. In scheduled-mask
    mode deaths maps zero-based layer indices to newly killed, flat row-major
    coordinates. In endogenous-mask mode the recipient uses upstream pruning
    with the supplied permissive signals. Controller feedback is bypassed.
    """
    layers = model.layers
    if model.phago is None or set(model.phago) != set(range(len(layers))):
        raise ValueError("Replay requires an attached mask for every layer")
    if len(gains_vector) != len(layers):
        raise ValueError("Need one effective gain per layer")
    if endogenous and (deaths or gates is None or len(gates) != len(layers)):
        raise ValueError("Endogenous pruning requires one gate per layer and no imposed deaths")
    if not endogenous and gates is not None:
        raise ValueError("Scheduled deaths require no pruning gates")
    logits, cache = model(x, return_acts=True)
    target = compute_pc_output_target(logits, y, pc_config.beta)
    states, errors = infer_replay_states(model, cache["r"], target, pc_config)
    if mismatch_out is not None:
        signals = extract_local_layer_signals_for_controller(states, errors)
        mismatch_out.extend(float(s["mismatch_signal"]) for s in signals)
    drives = compute_pc_fractional_weight_drives(model, states, errors, pc_config, pc_state.plasticity_state)
    gains = [torch.as_tensor(g, device=x.device, dtype=logits.dtype) for g in gains_vector]
    weights, biases = apply_astro_controller_gain_modulation_to_weight_updates(
        drives["base_weight_drives"], drives["base_bias_drives"], gains,
    )
    if set(deaths).difference(range(len(layers))):
        raise ValueError("Invalid layer in imposed mask schedule")
    for i, layer in enumerate(layers):
        mask = model.phago[i]
        if endogenous:
            mask.observe(weights[i], permissive_signal=gates[i])
        if pc_config.weight_decay > 0:
            layer.weight.mul_(1.0 - pc_config.lr_weights * pc_config.weight_decay)
        layer.weight.add_(pc_config.lr_weights * mask.masked_update(weights[i]))
        layer.bias.add_(pc_config.lr_weights * biases[i])
        if endogenous:
            mask.maybe_prune(weight=layer.weight)
        elif i in deaths:
            indices = torch.as_tensor(deaths[i], dtype=torch.long, device=x.device)
            alive = mask.alive_mask.view(-1)
            if indices.ndim != 1 or not torch.all((indices >= 0) & (indices < alive.numel())):
                raise ValueError("Invalid pruning index")
            if not torch.all(alive[indices]) or indices.numel() != indices.unique().numel():
                raise ValueError("A scheduled death must be newly applied exactly once")
            alive[indices] = False
            layer.weight.view(-1)[indices] = 0.0
    return PCTrainState(
        plasticity_state=pc_state.plasticity_state, astro_controller_state=None,
        total_neural_actions=pc_state.total_neural_actions + pc_config.infer_steps,
        pending_neural_actions=0,
    )
