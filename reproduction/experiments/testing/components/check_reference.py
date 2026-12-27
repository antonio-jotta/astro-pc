"""Compare PC drives with the archived PyTorch reference at identical weights and data."""
import argparse
import sys
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from probe import Config, local_drives, task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="path to astro-pc source (revision 2db791e)")
    args = parser.parse_args()
    sys.path.insert(0, str(args.reference.resolve()))
    import torch
    from controller import extract_local_layer_signals_for_controller
    from controller_configs import PCConfig
    from model import MLP
    from pc import compute_pc_instantaneous_weight_drives, compute_pc_output_target, run_pc_inference

    torch.set_num_threads(1)
    cfg = Config()
    (x,y), _, w, _ = task(0,cfg)
    x, y = x[:64], y[:64]
    # Nonzero biases also exercise the preactivation derivative at the correct location.
    b = [np.linspace(-.3, .2, a.shape[1]) for a in w]
    model = MLP(cfg.widths[0], cfg.widths[1:-1], cfg.widths[-1]).double()
    with torch.no_grad():
        for layer, weights, biases in zip(model.layers,w,b):
            layer.weight.copy_(torch.from_numpy(weights.T))
            layer.bias.copy_(torch.from_numpy(biases))
        logits, cache = model(torch.from_numpy(x), return_acts=True)
        target = compute_pc_output_target(logits, torch.from_numpy(y), cfg.beta)
        for steps in (1,50):
            settings = PCConfig(activation_function="tanh", infer_steps=steps, state_lr=cfg.state_step,
                                beta=cfg.beta, lr_weights=cfg.eta)
            states = run_pc_inference(model, cache["r"], target, settings)
            signals = extract_local_layer_signals_for_controller(states["x_states"], states["eps"])
            drives = compute_pc_instantaneous_weight_drives(model, states["x_states"], states["eps"], settings)
            dw, db, mismatch = local_drives(x, y, w, b, steps, cfg)
            observed = [*dw, *db, mismatch]
            expected = [*(t.numpy().T for t in drives["inst_weight_drives"]),
                        *(t.numpy() for t in drives["inst_bias_drives"]),
                        np.array([float(s["mismatch_signal"]) for s in signals])]
            for u,v in zip(observed,expected):
                assert_allclose(u, v, atol=2e-13, rtol=2e-13)
            error = max(np.abs(u-v).max() for u,v in zip(observed,expected))
            print(f"N={steps:d}, maximum absolute difference {error:.3g}")


if __name__ == "__main__":
    main()
