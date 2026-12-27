"""Production PC batch for the pinned 2db791e MNIST vendor: same algorithm, faster execution.

Every function reproduces the vendor's operations, reduction shapes and accumulation order in
float32; only the organisation of the computation changes. The vendor remains the reference.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import is_dataclass
from functools import cache
from importlib import import_module
from itertools import islice
import struct
from types import ModuleType

import torch
from torch import Tensor
import torch.nn.functional as F


def _predict(states: list[Tensor], first: Tensor, transposed: list[Tensor], biases: list[Tensor]):
    predictions = [first]
    for i in range(1, len(transposed)):
        v = states[i] @ transposed[i] + biases[i]
        predictions.append(v if i == len(transposed) - 1 else torch.tanh(v))
    return predictions, [x - mu for x, mu in zip(states[1:], predictions)]


def _infer(states: list[Tensor], weights: list[Tensor], biases: list[Tensor], steps: int, lr: float):
    states = states.copy()
    transposed = [w.t() for w in weights]
    # The input never changes. Do not substitute the free F.linear (fused bias).
    first = torch.tanh(states[0] @ transposed[0] + biases[0])
    mu, eps = _predict(states, first, transposed, biases)
    trace = []
    for _ in range(steps):
        for i in range(1, len(weights)):
            error = eps[i]
            if i < len(weights) - 1:
                # mu[i] is exactly tanh(v_next) from the pre-update states.
                error = error * (1.0 - mu[i] * mu[i])
            change = lr * (-eps[i - 1] + error @ weights[i])
            states[i] = states[i] + change
            trace.append(torch.mean(change ** 2))

        # The post-step residuals are also the next step's initial residuals.
        mu, eps = _predict(states, first, transposed, biases)
        trace.extend(torch.sum(e * e) for e in eps)

    # Vectorize only pointwise operations on the already reduced scalars.
    # A single reduction over a larger tensor would change rounding.
    n = len(weights) - 1
    scalars = torch.stack(trace).view(steps, 2 * n + 1)
    changes = torch.sqrt(scalars[:, :n] + 1e-12)
    energy = first.new_zeros(steps)
    for term in (0.5 * scalars[:, n:]).unbind(1):
        energy = energy + term
    return states, mu, eps, torch.cat((changes, energy[:, None]), dim=1)


def _traces(trace):
    energies, updates = [], []
    for row in trace.tolist():
        # The original += accumulates individually rounded layer RMS values in Python.
        total = 0.0
        for value in row[:-1]:
            total += value
        updates.append(total)
        energies.append(row[-1])
    return energies, updates


class _Graph:
    """Capture only pure tensor work; never capture seeds, state mutations or I/O."""

    def __init__(self, function, inputs: tuple[list[Tensor], ...]):
        self.inputs = [[x.clone() for x in group] for group in inputs]
        self.graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                function(*self.inputs)
            with torch.cuda.graph(self.graph, stream=stream):
                self.outputs = function(*self.inputs)
        current.wait_stream(stream)

    def replay(self, inputs: tuple[list[Tensor], ...]):
        for static, current in zip(self.inputs, inputs, strict=True):
            for dest, source in zip(static, current, strict=True):
                dest.copy_(source)
        self.graph.replay()
        return self.outputs


def check_bits(a, b, path: str) -> None:
    """Compare values, including signed zeros and the bits of Python doubles."""
    error = f"Optimized MNIST: bitwise mismatch at {path}"
    if type(a) is not type(b):
        raise RuntimeError(error)
    if isinstance(a, Tensor):
        if (a.dtype != b.dtype or a.shape != b.shape or a.device != b.device or not torch.equal(
                a.contiguous().view(-1).view(torch.uint8), b.contiguous().view(-1).view(torch.uint8))):
            raise RuntimeError(error)
    elif is_dataclass(a):
        check_bits(vars(a), vars(b), path)
    elif isinstance(a, dict):
        if list(a) != list(b):
            raise RuntimeError(error)
        for k in a:
            check_bits(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (tuple, list, deque)):
        if len(a) != len(b) or (isinstance(a, deque) and a.maxlen != b.maxlen):
            raise RuntimeError(error)
        for i, (left, right) in enumerate(zip(a, b)):
            check_bits(left, right, f"{path}[{i}]")
    elif isinstance(a, float):
        if struct.pack("d", a) != struct.pack("d", b):
            raise RuntimeError(error)
    elif a != b:
        raise RuntimeError(error)


def check_batch(oracle, expected, model, actual) -> None:
    check_bits(expected, actual, "batch")
    check_bits(oracle.state_dict(), model.state_dict(), "model")
    check_bits(bool(oracle.phago), bool(model.phago), "phago")
    if model.phago:
        check_bits({i: p.state_dict() for i, p in oracle.phago.items()},
                   {i: p.state_dict() for i, p in model.phago.items()}, "phago")


class LocalStep:
    """Pure inference and local plasticity, with a separate graph for the last batch."""

    def __init__(self, pc: ModuleType):
        self.pc = pc
        self.graphs: dict[tuple, _Graph] = {}
        self.checked: set[tuple] = set()

    def __call__(self, model, x_init, output_target, cfg, memory):
        if cfg.activation_function != "tanh" or cfg.infer_steps < 1 or len(model.layers) < 2:
            raise ValueError("Optimized MNIST requires the reference tanh network and a positive step count.")
        states = [*x_init[:-1], output_target.detach()]
        weights = [self.pc.get_effective_weight(model, i) for i in range(len(model.layers))]
        biases = [layer.bias for layer in model.layers]
        k = cfg.frac_memory_len
        history = [list(h)[:k] for layer in memory.layers for h in (layer.weight_history, layer.bias_history)]
        inputs = (states, weights, biases, [memory.kernel], *history)
        key = (cfg.infer_steps, cfg.state_lr, k,
               tuple((x.device, x.dtype, x.shape, x.stride()) for group in inputs for x in group))

        def compute(initial, w, b, kernel, *past):
            inferred = _infer(initial, w, b, cfg.infer_steps, cfg.state_lr)
            return inferred, _drives(self.pc, *inferred[:3], kernel[0], past)

        # Do not pad partial histories: even a zero term would be an extra addition.
        capture = output_target.is_cuda and all(len(h) == k for h in history)
        if capture:
            if key not in self.graphs:
                self.graphs[key] = _Graph(compute, inputs)
            inferred, drives = self.graphs[key].replay(inputs)
        else:
            inferred, drives = compute(*inputs)
        states, mu, eps, trace = inferred
        result = dict(x_states=states, mu=[None, *mu], eps=[None, *eps])
        if key not in self.checked:
            energies, updates = _traces(trace)
            check_bits(self.pc.run_pc_inference(model, x_init, output_target, cfg),
                       dict(**result, energy_trace=energies, state_update_trace=updates), "inference")
            self.checked.add(key)
        weights, biases, stats, instantaneous = drives
        for layer, (dw, db) in zip(memory.layers, instantaneous, strict=True):
            # Replay overwrites its outputs. Only independent tensors enter the checkpoint.
            layer.weight_history.appendleft(dw.clone() if capture else dw)
            layer.bias_history.appendleft(db.clone() if capture else db)
        return result, trace, weights, biases, stats


def _rms(x: Tensor) -> Tensor:
    return torch.sqrt(torch.mean(x * x) + 1e-12)


def _drives(pc: ModuleType, states, predictions, errors, kernel, past):
    weights, biases, diagnostics, instantaneous = [], [], [], []
    for i, error in enumerate(errors):
        pre = states[i]
        factor = error
        if i + 1 < len(errors):
            mu = predictions[i]
            factor = error * (1.0 - mu * mu)
        drive = factor.t() @ pre / max(1, pre.shape[0])
        bias = factor.mean(dim=0)
        instantaneous.append((drive, bias))
        w = pc._aggregate_fractional_history([drive, *past[2 * i]], kernel)
        b = pc._aggregate_fractional_history([bias, *past[2 * i + 1]], kernel)
        weights.append(w)
        biases.append(b)
        a_flat, b_flat = drive.reshape(-1), w.reshape(-1)
        denom = (a_flat.norm(p=2) * b_flat.norm(p=2)).clamp_min(1e-12)
        diagnostics.append(torch.stack((_rms(error), _rms(drive), _rms(bias), _rms(w), _rms(b),
                                        torch.dot(a_flat, b_flat), denom)))
    return weights, biases, torch.stack(diagnostics, dim=1), instantaneous


@cache
def _neighborhood(size: int, radius: int, device: torch.device, dtype: torch.dtype):
    indices, widths, weights = [], [], []
    for i in range(size):
        row = [j for j in range(max(0, i - radius), min(size, i + radius + 1)) if j != i]
        indices.extend(row)
        widths.append(len(row))
        w = torch.tensor([1.0 / abs(i - j) for j in row], device=device, dtype=dtype)
        weights.append(w / w.sum().clamp_min(1e-12))
    return torch.tensor(indices, device=device), tuple(widths), torch.cat(weights)


def _neighbors(values: Tensor, radius: int):
    indices, widths, weights = _neighborhood(values.numel(), radius, values.device, values.dtype)
    edges = values[indices]
    # Preserve each original reduction's length and order, including the end layers.
    increments = torch.stack([row.sum() for row in (weights * edges).split(widths)])
    return increments, edges


def _controller_tick(pc, astro, signals, cfg):
    if not (cfg.state_coupling_enabled and cfg.state_coupling_radius > 0 and cfg.state_coupling_strength):
        return pc.recompute_all_astro_controller_states(astro, signals, cfg)
    controller = import_module("controller")
    states = controller._stack_scalar_tensors([layer.astro_state for layer in astro.layers])
    neighbors, _ = _neighbors(torch.tanh(states), cfg.state_coupling_radius)
    terms = cfg.state_coupling_strength * neighbors
    layers = [
        controller.update_layer_astro_controller_state(layer, signal, astro.kernel, cfg, term)
        for layer, signal, term in zip(astro.layers, signals, terms, strict=True)
    ]
    return controller.AstroCState(astro.kernel, layers)


def _active_leakage(astro, base, radius: int):
    gains = torch.stack(base)
    baselines = torch.stack([layer.leak_baseline for layer in astro.layers])
    local = (gains - baselines).clamp_min(0.0)
    increments, edges = _neighbors(local, radius)
    effective = gains + increments
    # Subtract the rounded gains; the received signal is not the raw increment.
    received = (effective - gains).clamp_min(0.0)
    counts = torch.stack([(x > 0.0).sum() for x in (local, increments, edges)])
    reductions = torch.stack((baselines.mean(), increments.mean(), increments.max(),
                              increments.sum(), edges.mean()))
    sources, receivers, active_edges = counts.tolist()
    baseline_mean, mean, peak, total, excess, *values = torch.cat((reductions, baselines)).tolist()
    metrics = dict(
        astro_controller_leak_active=1.0,
        astro_controller_leak_baselines=values,
        astro_controller_leak_baseline_mean=baseline_mean,
        astro_controller_leak_baseline_frozen=1.0,
        astro_controller_num_active_sources=sources,
        astro_controller_num_receiving_layers=receivers,
        astro_controller_num_active_edges=active_edges,
        astro_controller_leak_increment_mean=mean,
        astro_controller_leak_increment_max=peak,
        astro_controller_leak_increment_sum=total,
        astro_controller_source_excess_mean=excess,
    )
    return list(effective), metrics, list(local), list(received), list(local + received)


def _controller_metrics(astro, base, effective, leakage):
    base_values = torch.stack(base)
    gains = torch.stack(effective)
    states = torch.stack([layer.astro_state for layer in astro.layers])
    coupling = torch.stack([layer.last_state_coupling for layer in astro.layers])
    fields = dict(
        astro_controller_base_gains=base_values,
        astro_controller_effective_gains=gains,
        astro_controller_gain_mean=gains.mean(),
        astro_controller_base_gain_mean=base_values.mean(),
        astro_controller_state_values=states,
        astro_controller_state_mean=states.mean(),
        astro_controller_state_abs_mean=states.abs().mean(),
        astro_controller_state_max_abs=states.abs().max(),
        astro_controller_mismatch_signal_mean=torch.stack([s.last_mismatch_signal for s in astro.layers]).mean(),
        astro_controller_state_input_mean=torch.stack([s.last_state_input for s in astro.layers]).mean(),
        astro_controller_state_coupling_mean=coupling.mean(),
        astro_controller_state_coupling_abs_mean=coupling.abs().mean(),
        astro_controller_state_coupling_max_abs=coupling.abs().max(),
    )
    values = iter(torch.cat([t.reshape(-1) for t in fields.values()]).tolist())
    metrics = {key: list(islice(values, t.numel())) if t.ndim else next(values) for key, t in fields.items()}
    return {**metrics, **leakage}


def _between_prunes(modules):
    counts, diagnostics = [], []
    for p in modules:
        # The early exits in maybe_prune reset exactly these three counters.
        p.last_num_candidates = p.last_num_selected = p.last_num_newly_pruned = 0
        counts.append(p.alive_mask.sum())
        signal = p.last_leak_signal.clamp_min(0.0)
        pressure = signal * p.last_weakness
        diagnostics.append(torch.stack((p.last_usefulness.mean(), p.last_weakness.mean(),
                                        signal, pressure.mean(), pressure.max())))
    useful, weak, signals, means, maxima = torch.stack(diagnostics, dim=1).tolist()
    alive = torch.stack(counts).tolist()
    sizes = [p.alive_mask.numel() for p in modules]
    n = len(sizes)
    return dict(
        phago_did_prune_layers=[0.0] * n,
        phago_alive_fraction_layers=[a / b for a, b in zip(alive, sizes)],
        phago_hard_pruned_fraction_layers=[(b - a) / b for a, b in zip(alive, sizes)],
        phago_soft_pruned_fraction_layers=[0.0] * n,
        phago_mean_soft_mask_layers=[1.0] * n,
        phago_mean_usefulness_layers=useful,
        phago_mean_weakness_layers=weak,
        phago_mean_leak_signal_layers=signals,
        phago_mean_permissive_signal_layers=signals.copy(),
        phago_mean_pruning_pressure_layers=means,
        phago_max_pruning_pressure_layers=maxima,
        phago_num_candidates_layers=[0.0] * n,
        phago_num_selected_layers=[0.0] * n,
        phago_num_newly_pruned_layers=[0.0] * n,
    )


def _apply(pc, model, weights, biases, cfg, signals):
    modules = [model.phago[i] for i in range(len(model.layers))] if pc.use_phagocytosis(model, cfg) else []
    if any(p.step_count + 1 >= p.cfg.warmup_steps and (p.step_count + 1) % p.cfg.prune_every == 0
           for p in modules):
        return pc.apply_pc_weight_drives(model, weights, biases, cfg, signals)
    diagnostics = []
    for i, (layer, dw, db) in enumerate(zip(model.layers, weights, biases, strict=True)):
        before = layer.weight.clone()
        if modules:
            modules[i].observe(dw.detach(), permissive_signal=signals[i] if signals is not None else 0.0)
            dw = modules[i].masked_update(dw)
        layer.weight.add_(cfg.lr_weights * dw)
        layer.bias.add_(cfg.lr_weights * db)
        diagnostics.append(torch.stack((_rms(dw), _rms(layer.weight), _rms(layer.weight - before))))
    phago = _between_prunes(modules) if modules else {}
    dw_rms, w_rms, delta = torch.stack(diagnostics, dim=1).tolist()
    return dict(dW_rms_layers=dw_rms, weight_rms_layers=w_rms,
                applied_weight_delta_rms_layers=delta, **phago)


_GATE_KEYS = (
    ("astro_controller_local_gain_excess_layers", "astro_controller_local_gain_excess_mean"),
    ("astro_controller_received_leak_layers", "astro_controller_received_leak_mean"),
    ("astro_controller_phago_permissive_layers", "astro_controller_phago_permissive_mean"),
)


class TrainBatch:
    """Batch scalar reads; leave pruning decisions and checkpoint classes upstream."""

    def __init__(self, pc: ModuleType):
        self.pc = pc
        self.reference = pc.pc_train_batch
        self.local = LocalStep(pc)
        self.checked: set[tuple] = set()
        self.last_controller = None
        self.last_cfg = None

    def __call__(self, model, x, y, cfg, state):
        if cfg.grad_clip is not None or cfg.weight_decay != 0:
            raise ValueError("Optimized MNIST requires the reference clipping and weight decay settings.")
        astro = state.astro_controller_state
        history = min(len(state.plasticity_state.layers[0].weight_history), cfg.frac_memory_len)
        phase = (state.pending_neural_actions, astro.layers[0].leak_baseline_count) if astro else None
        after_prune = bool(model.phago) and any(p.last_num_newly_pruned for p in model.phago.values())
        key = (cfg, x.device, x.shape, history, phase, after_prune)
        if key in self.checked:
            return self._train(model, x, y, cfg, state)
        # Also check the actual training path on the worker's hardware/software.
        oracle, saved = deepcopy((model, state))
        expected = self.reference(oracle, x, y, cfg, saved)
        actual = self._train(model, x, y, cfg, state)
        check_batch(oracle, expected, model, actual)
        self.checked.add(key)
        return actual

    def _control(self, cfg, astro, inferred, total, pending):
        pc = self.pc
        updated = pc.should_update_astro_controller(total, pending, cfg)
        if updated:
            signals = pc.extract_local_layer_signals_for_controller(inferred["x_states"], inferred["eps"])
            astro = _controller_tick(pc, astro, signals, cfg)
            pending = pending % cfg.update_period_steps if cfg.update_period_steps > 0 else 0

        # The vendor replaces the controller on each tick. Between ticks neither
        # its baselines nor its gains, gates or diagnostics depend on the batch.
        if astro is not self.last_controller or cfg != self.last_cfg:
            base = pc.get_layer_plasticity_gains(astro)
            astro = pc.update_learned_leak_baselines(astro, base, cfg, updated)
            if cfg.leak_enabled and cfg.leak_radius > 0 and all(s.leak_baseline_frozen for s in astro.layers):
                self.gains, leakage, local, received, self.gates = _active_leakage(astro, base, cfg.leak_radius)
            else:
                self.gains, leakage = pc.apply_astrocytic_gain_leakage(base, astro, cfg)
                local, received, self.gates = pc.compute_phago_permissive_signals(astro, base, self.gains)
            self.controller_metrics = _controller_metrics(astro, base, self.gains, leakage)
            self.gate_metrics = {}
            gates = torch.stack(local + received + self.gates).view(3, -1).tolist()
            for (layer_key, mean_key), values in zip(_GATE_KEYS, gates):
                self.gate_metrics[layer_key] = values
                self.gate_metrics[mean_key] = sum(values) / len(values)
            self.gate_metrics["astro_controller_phago_permissive_max"] = max(
                self.gate_metrics["astro_controller_phago_permissive_layers"]
            )
            self.last_controller = astro
            self.last_cfg = cfg
        metrics = {
            **self.controller_metrics,
            "astro_controller_total_neural_actions": total,
            "astro_controller_pending_neural_actions": pending,
            "astro_controller_controller_updated": float(updated),
            **self.gate_metrics,
        }
        return astro, pending, metrics

    @torch.no_grad()
    def _train(self, model, x, y, cfg, state):
        pc = self.pc
        logits, cache = model(x, return_acts=True)
        before = F.cross_entropy(logits, y)
        correct = (logits.argmax(dim=1) == y).sum()
        target = pc.compute_pc_output_target(logits, y, cfg.beta)
        inferred, trace, weights, biases, stats = self.local(model, cache["r"], target, cfg, state.plasticity_state)
        total = state.total_neural_actions + cfg.infer_steps
        pending = state.pending_neural_actions + cfg.infer_steps
        astro = state.astro_controller_state
        controller, signals = {}, None
        if cfg.astro_controller.enabled and astro is not None:
            astro, pending, controller = self._control(cfg.astro_controller, astro, inferred, total, pending)
            weights, biases = pc.apply_astro_controller_gain_modulation_to_weight_updates(weights, biases, self.gains)
            signals = self.gates
        update = _apply(pc, model, weights, biases, cfg, signals)
        after = F.cross_entropy(model(x), y)
        loss, final = torch.stack((before, after)).tolist()
        energies, updates = _traces(trace)
        eps, g, gb, m, mb, dots, norms = stats.tolist()
        # These divisions are Python double operations in the frozen implementation.
        metrics = dict(
            ce_before=loss, ce_after=final, delta_ce=final - loss,
            pc_energy_trace=energies, pc_state_update_trace=updates,
            pc_eps_rms_layers=eps, pc_M_rms_layers=m,
            pc_M_over_G_layers=[a / max(b, 1e-12) for a, b in zip(m, g)],
            pc_cos_G_M_layers=[a / b for a, b in zip(dots, norms)],
            pc_mb_rms_layers=mb, pc_G_rms_layers=g, pc_gb_rms_layers=gb,
            **update, **controller,
        )
        return loss, int(correct.item()), metrics, pc.PCTrainState(state.plasticity_state, astro, total, pending)
