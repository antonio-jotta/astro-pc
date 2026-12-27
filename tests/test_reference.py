"""CPU checks for shared learning rules and the pinned MNIST implementation."""

from pathlib import Path
import random
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.nn.utils import parameters_to_vector

# The frozen reference runs in its own interpreter with the vendor as cwd.
VENDOR_RUN = Path.cwd().name == "vendor" and (Path.cwd() / "pc.py").is_file()
if VENDOR_RUN:
    from astro_phagocytosis import AstroPhagocytosis
    from checkpointing import load_training_checkpoint, save_training_checkpoint
    from config import Config
    from controller_configs import AstroPhagoConfig
    from early_stopping import EarlyStoppingState
    import exp_context_switching as context
    from exp_fgsm import fgsm_batch
    from exp_static_corruptions import apply_corruption
    from pc import initialize_pc_train_state, pc_train_batch
    from train import build_model
else:
    from astropc.core.phagocytosis import AstroPhagocytosis
    from astropc.utils.checkpointing import load_training_checkpoint, save_training_checkpoint
    from astropc.core.config import AstroPhagoConfig, Config
    from astropc.core.early_stopping import EarlyStoppingState
    from astropc.core.pc import initialize_pc_train_state, pc_train_batch
    from astropc.core.training import build_model


CPU = torch.device("cpu")
X = torch.tensor([[0.2, -0.4], [0.9, 0.1], [-0.7, 0.8]])
Y = torch.tensor([1, 0, 1])


def close(actual, expected):
    torch.testing.assert_close(
        torch.as_tensor(actual), torch.tensor(expected), rtol=1e-6, atol=1e-7
    )


def example(active):
    cfg = Config(
        seed=17, device="cpu", dataset="xor", hidden_dims=(2,),
        pc_frac_memory_len=2 if active else 0, pc_infer_steps=3,
        astro_controller_update_period_steps=3, astro_controller_enabled=active,
        astro_controller_state_coupling_enabled=active,
        astro_controller_leak_enabled=active, phago_enabled=active,
    )
    cfg.validate()
    torch.manual_seed(cfg.seed)
    model = build_model(cfg, CPU)
    pc = cfg.make_method_cfg()
    return model, pc, initialize_pc_train_state(model, pc)


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        random.seed(17)

    @torch.no_grad()
    def test_initialization_and_first_update(self):
        initial = [
            -0.09299693, 0.04965244, 0.46698564, -0.53193724, -0.66564053, 0.06985663,
            -0.16618267, 0.06542110, -0.04486127, -0.68284917, -0.67686862, -0.18890090,
            -0.41669780, -0.43521610, -0.20599432, -0.39888039, -0.70695722, -0.50831789,
        ]
        for active, after, expected in (
            (False, 0.56647366, [
                -0.09324976, 0.04967002, 0.46879682, -0.53172565, -0.66550994, 0.06921502,
                -0.15992221, 0.08920042, -0.05092342, -0.70587528, -0.69425678, -0.17206350,
            ]),
            (True, 0.56955457, [
                -0.09312680, 0.04966147, 0.46791598, -0.53182852, -0.66557348, 0.06952705,
                -0.16288333, 0.07795312, -0.04805610, -0.69498420, -0.68603241, -0.18002737,
            ]),
        ):
            with self.subTest(astro=active):
                model, pc, state = example(active)
                close(parameters_to_vector(model.parameters()), initial)
                loss, correct, metrics, state = pc_train_batch(model, X, Y, pc, state)
                self.assertEqual(correct, 2)
                close([loss, metrics["ce_after"]], [0.57308412, after])
                close(metrics["pc_energy_trace"], [5.13514805, 5.06692171, 5.00355911])
                close(parameters_to_vector(model.layers.parameters()), expected)
                self.assertEqual(state.total_neural_actions, 3)
                self.assertEqual(state.astro_controller_state is not None, active)

    @torch.no_grad()
    def test_paper_inference_budget_and_controller_clock(self):
        cfg = Config(device="cpu", seed=17, dataset="xor", hidden_dims=(3, 2), pc_frac_memory_len=2)
        torch.manual_seed(cfg.seed)
        model = build_model(cfg, CPU)
        pc = cfg.make_method_cfg()
        state = initialize_pc_train_state(model, pc)
        _, _, first, state = pc_train_batch(model, X, Y, pc, state)
        self.assertEqual((state.total_neural_actions, state.pending_neural_actions), (50, 50))
        close(first["astro_controller_effective_gains"], [1.0, 1.0, 1.0])
        close(first["pc_G_rms_layers"], [0.01137379, 0.10858404, 0.59270507])
        _, _, second, state = pc_train_batch(model, X * 2, Y, pc, state)
        self.assertEqual((state.total_neural_actions, state.pending_neural_actions), (100, 0))
        close(second["astro_controller_effective_gains"], [1.00020993, 1.02272832, 1.01953363])
        close([second["pc_energy_trace"][-1], second["ce_after"]], [3.87555742, 0.60947275])

    @torch.no_grad()
    def test_memory_coupling_and_leakage_after_warmup(self):
        model, pc, state = example(True)
        for step in range(1, 7):
            _, _, metrics, state = pc_train_batch(model, X * step, Y, pc, state)
            self.assertEqual(metrics["astro_controller_leak_active"], float(step >= 5))
        close(state.plasticity_state.kernel, [0.51339078, 0.28482136, 0.20178783])
        memory = state.plasticity_state.layers[1]
        close(torch.stack(list(memory.weight_history)), [
            [[0.04971516, 0.15273692], [-0.04769792, -0.14653917]],
            [[0.06972878, 0.17251088], [-0.06701312, -0.16579227]],
            [[0.08349649, 0.21014084], [-0.08040651, -0.20236427]],
        ])
        close(torch.stack(list(memory.bias_history)), [
            [-0.29887488, 0.28674737], [-0.31277266, 0.30059144], [-0.31530538, 0.30363694],
        ])
        layers = state.astro_controller_state.layers
        close([s.astro_state for s in layers], [0.09877972, 0.34457868])
        close([s.last_state_coupling for s in layers], [0.15334551, 0.03934322])
        close([s.leak_baseline for s in layers], [1.00055099, 1.02653420])
        close(metrics["astro_controller_received_leak_layers"], [0.05635548, 0.02406394])
        close(metrics["astro_controller_effective_gains"], [1.08097041, 1.10695362])
        close(parameters_to_vector(model.layers.parameters()), [
            -0.09523274, 0.04974204, 0.47286436, -0.52706259, -0.66486001, 0.06763858,
            -0.13244158, 0.17195967, -0.07741522, -0.78568476, -0.79919100, -0.07095309,
        ])

    def test_pruning_gate_patience_and_budget(self):
        cfg = AstroPhagoConfig(warmup_steps=1, prune_every=1, hard_patience=2,
                               max_prune_fraction=0.25)
        weights = torch.ones(2, 2)
        pruning = AstroPhagocytosis(weights.shape, cfg=cfg)
        drive = torch.tensor([[0.2, 0.1], [1.0, 2.0]])
        for signal, count in [(1, 0), (0, 0), (1, 0), (1, 1), (1, 0), (1, 0)]:
            pruning.observe(drive, permissive_signal=signal)
            self.assertEqual(pruning.maybe_prune(weights)["num_newly_pruned"], count)
        self.assertEqual(pruning.alive_mask.tolist(), [[True, False], [True, True]])
        close(weights, [[1.0, 0.0], [1.0, 1.0]])
        close(pruning.masked_update(drive), [[0.2, 0.0], [1.0, 2.0]])

    @torch.no_grad()
    def test_checkpoint_continues_same_batch_order_and_update(self):
        model, pc, state = example(True)
        for step in range(1, 5):
            order = torch.randperm(len(Y))
            _, _, metrics, state = pc_train_batch(model, X[order] * step, Y[order], pc, state)
        model.phago[0].alive_mask[0, 1] = False
        stop = EarlyStoppingState(best_metric=0.75, metric_bad_epochs=2)
        with TemporaryDirectory() as folder:
            rng = torch.get_rng_state()
            save_training_checkpoint(
                folder, epoch=1, elapsed_time_seconds=1.0, training_finished=False,
                stop_reason=None, model=model, bp_optimizer=None, pc_state=state,
                early_stop_state=stop, metrics_logging=[{"epoch": 1}], method_metrics=[metrics],
            )
            draw, order = random.random(), torch.randperm(len(Y))
            expected = pc_train_batch(model, X[order], Y[order], pc, state)
            restored, config, _ = example(True)
            checkpoint = load_training_checkpoint(folder, model=restored, bp_optimizer=None, device=CPU)
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertEqual(checkpoint["early_stop_state"], stop)
            self.assertEqual(checkpoint["metrics_logging"], [{"epoch": 1}])
            self.assertEqual(checkpoint["method_metrics"], [metrics])
            self.assertEqual(random.random(), draw)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertTrue(torch.equal(torch.randperm(len(Y)), order))
            actual = pc_train_batch(restored, X[order], Y[order], config, checkpoint["pc_state"])
            self.assertEqual(actual[:3], expected[:3])
            torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
            for i, original in model.phago.items():
                torch.testing.assert_close(restored.phago[i].state_dict(), original.state_dict(),
                                           atol=0, rtol=0)


if VENDOR_RUN:
    class MnistReferenceTests(unittest.TestCase):
        def test_corruptions_and_context_cue(self):
            image = torch.arange(784, dtype=torch.float32).reshape(1, 28, 28) / 783
            samples = {
                "clean": [0.0, 0.03448276, 0.51468712, 1.0],
                "gaussian_noise": [0.27757338, 0.37423810, 0.69753104, 1.0],
                "motion_blur": [0.00348311, 0.03099965, 0.51468712, 0.99651694],
                "pixelation": [0.0, 0.02809706, 0.39974457, 0.81481481],
                "brightness": [0.25, 0.28448275, 0.76468712, 1.0],
            }
            before = torch.get_rng_state()
            for mode, expected in samples.items():
                out = apply_corruption(image, corruption=mode, idx=7, noise_seed=12345,
                                       gaussian_std=0.275, brightness_delta=0.25,
                                       motion_kernel=11, pixel_size=5)
                close(out.flatten()[[0, 27, 403, 783]], expected)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            with patch.object(context.datasets, "MNIST", return_value=[(image, 2)]):
                data = context.ContextMNIST(
                    ".", train=False, context_id=1, num_contexts=3, context_label="brightness",
                    label_perm=torch.tensor([2, 0, 1]), corruption="brightness", context_scale=2.0,
                )
                x, label = data[0]
            self.assertEqual((x.shape, label), ((787,), 1))
            close(x[-3:], [0.0, 2.0, 0.0])
            torch.testing.assert_close(x[:784], ((image + 0.25).clamp(max=1) - 0.1307).flatten() / 0.3081)

        def test_fgsm_in_pixel_units_with_clipping(self):
            x = (torch.tensor([[0.01, 0.5], [0.98, 0.04]]) - 0.1307) / 0.3081
            adv = fgsm_batch(torch.nn.Identity(), x, torch.tensor([0, 1]), epsilon=0.05)
            close(adv * 0.3081 + 0.1307, [[0.0, 0.55], [1.0, 0.0]])
