"""Isolated flat-module tests of the optimized MNIST worker. Pass --cuda for capture and replay."""

from copy import deepcopy
from importlib import import_module
from pathlib import Path
import pickle
import random
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduction.experiments import optimized_pc, run_experiments
from reproduction.experiments.optimized_pc import TrainBatch, check_batch, check_bits
from reproduction.experiments.worker import CachedLoader, Diagnostics, VENDOR, verify_runtime

verify_runtime()
sys.path.insert(0, str(VENDOR))
pc = import_module("pc")
train = import_module("train")
config = import_module("config")
engine = import_module("engine")
checkpointing = import_module("checkpointing")
static = import_module("exp_static_corruptions")
switching = import_module("exp_context_switching")
from reproduction.experiments.switch_protocol import TEST_NOISE_RULE, install
install(switching)
device = torch.device("cuda" if "--cuda" in sys.argv else "cpu")
torch.set_num_threads(1)


def paired(cfg, batches, *, sizes=(64,), shared=None, generator=None):
    """Train the vendor and the optimized batch side by side; every update must agree bitwise."""
    train.set_seed(cfg.seed)
    method = cfg.make_method_cfg()
    model = train.build_model(cfg, device)
    state = pc.initialize_pc_train_state(model, method)
    candidate, fast_state = deepcopy((model, state))
    batch = shared or TrainBatch(pc)
    generator = generator or torch.Generator().manual_seed(123)
    inputs, classes = cfg.model_dims()
    events = ticks = 0
    for i in range(batches):
        n = sizes[i % len(sizes)]
        x = torch.randn(n, inputs, generator=generator).to(device)
        y = torch.randint(0, classes, (n,), generator=generator).to(device)
        expected = pc.pc_train_batch(model, x, y, method, state)
        actual = batch(candidate, x, y, method, fast_state)
        check_batch(model, expected, candidate, actual)
        state, fast_state = expected[-1], actual[-1]
        events += int(sum(expected[2].get("phago_num_newly_pruned_layers", ())))
        ticks += int(expected[2].get("astro_controller_controller_updated", 0))
    return events, ticks


def small(**overrides):
    # Six layers, frequent controller ticks and a high pruning cap reach every branch quickly.
    settings = dict(seed=3, device=device.type, dataset="xor", hidden_dims=(12, 10, 8, 6, 5), pc_infer_steps=7,
                    astro_controller_update_period_steps=14, phago_max_prune_fraction=0.2)
    cfg = config.Config(**{**settings, **overrides})
    cfg.validate()
    return cfg


class OptimizedWorkerTests(unittest.TestCase):
    def test_gaussian_switching_splits(self):
        # Identical image content exposes any repetition of the noise field.
        item = (torch.full((1, 28, 28), 0.5), 2)
        samples = {True: [item] * 60_000, False: [item] * 10_000}
        kwargs = dict(root=".", batch_size=2, num_workers=0, pin_memory=False,
                      context_task="corruption", context_sequence=["clean", "gaussian_noise"],
                      context_scale=1, train_subset=None, test_subset=None,
                      gaussian_std=.275, brightness_delta=.25, motion_kernel=11, pixel_size=5)
        with patch.object(datasets, "MNIST", side_effect=lambda train, **_: samples[train]):
            for seed in range(25):
                train_loaders, test, info, _, _ = switching.make_context_loaders(seed=seed, **kwargs)
                training = train_loaders["gaussian_noise"].dataset
                evaluation = test["gaussian_noise"].dataset
                self.assertEqual((training.noise_seed, len(training)), (34_000 + seed, 60_000))
                self.assertEqual((evaluation.noise_seed, len(evaluation)),
                                 (1_000_000 + 10_000 * seed, 10_000))
                self.assertEqual(info["gaussian_noise"]["test_noise_seed"], TEST_NOISE_RULE)
                self.assertNotIn("test_noise_seed", info["clean"])

            # The frozen implementation reused train[j+1000] for test[j].
            old, old_test, *_ = switching.make_context_loaders.__wrapped__(seed=24, **kwargs)
            prior = old["gaussian_noise"].dataset[1000][0]
            self.assertTrue(torch.equal(prior, old_test["gaussian_noise"].dataset[0][0]))
            self.assertTrue(torch.equal(prior, training[1000][0]))
            self.assertFalse(torch.equal(prior, evaluation[0][0]))

            # Reconstruct the expected test pixels independently of the loader.
            generator = torch.Generator().manual_seed(1_000_000 + 10_000 * 24)
            noise = torch.randn((1, 28, 28), generator=generator)
            pixels = (0.5 + .275 * noise).clamp(0, 1)
            expected_pixels = (pixels.flatten() - 0.1307) / 0.3081
            self.assertTrue(torch.equal(evaluation[0][0][:784], expected_pixels))

            # Exercise the actual first pass, the cache and repeat evaluation.
            samples[False] = [item] * 2
            expected = torch.stack([evaluation[i][0] for i in range(2)])
            for loader in (DataLoader, CachedLoader):
                with patch.object(switching, "DataLoader", loader):
                    _, test, info, _, _ = switching.make_context_loaders(seed=24, **kwargs)
                    self.assertEqual(info["gaussian_noise"]["test_noise_seed"], TEST_NOISE_RULE)
                    for _ in range(2):
                        (batch, labels), = list(test["gaussian_noise"])
                        self.assertTrue(torch.equal(expected, batch))
                        self.assertEqual(labels.tolist(), [2, 2])

    def test_strict_comparison(self):
        for a, b in ((0., -0.), (torch.tensor(0.), torch.tensor(-0.)),
                     (1., 1.0000000000000002), (torch.ones(3), torch.ones(3, dtype=torch.float64))):
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                check_bits(a, b, "probe")
        with patch.object(torch, "get_float32_matmul_precision", return_value="high"):
            with self.assertRaisesRegex(RuntimeError, "TF32"):
                verify_runtime()

    def test_every_inference_step(self):
        train.set_seed(5)
        cfg = static.make_variant_config(train.Config(device=device.type), 5, "full_astro_pc")
        method = cfg.make_method_cfg()
        model = train.build_model(cfg, device)
        model.phago[0].alive_mask[::3] = False
        state = pc.initialize_pc_train_state(model, method)
        for _ in range(method.frac_memory_len):
            x = torch.randn(64, 784, device=device)
            y = torch.randint(0, 10, (64,), device=device)
            state = pc.pc_train_batch(model, x, y, method, state)[-1]
        candidate, fast_state = deepcopy((model, state))
        batch = TrainBatch(pc)
        expected, actual = [], []
        original, optimized = pc._forward_predictions_from_states, optimized_pc._predict

        def record_reference(model, x_states, activation_function):
            mu, eps = original(model, x_states, activation_function)
            expected.append((x_states.copy(), mu[1:], eps[1:]))
            return mu, eps

        def record_fast(states, *args):
            mu, eps = optimized(states, *args)
            # Hold the intermediate graph tensors so replay also updates the probes.
            if device.type == "cpu" or torch.cuda.is_current_stream_capturing():
                actual.append((states.copy(), mu, eps))
            return mu, eps

        for _ in range(2):
            x = torch.randn(64, 784, device=device)
            y = torch.randint(0, 10, (64,), device=device)
            expected.clear()
            if device.type == "cpu":
                actual.clear()
            with patch.object(pc, "_forward_predictions_from_states", record_reference):
                baseline = pc.pc_train_batch(model, x, y, method, state)
            with patch.object(optimized_pc, "_predict", record_fast):
                result = batch(candidate, x, y, method, fast_state)
            self.assertEqual(len(actual), method.infer_steps + 1)
            check_bits([expected[0], *expected[1::2]], actual, "inference steps")
            check_batch(model, baseline, candidate, result)
            state, fast_state = baseline[-1], result[-1]

    def test_ablations_and_switching(self):
        batch = TrainBatch(pc)
        base = train.Config(device=device.type, hidden_dims=(16, 16, 12))
        for spec in switching.variant_specs(base, [*run_experiments.ABLATIONS, "passive_astro_pc"]):
            train.set_seed(5)
            cfg = switching.make_cfg(base, seed=5, **spec["overrides"])
            method = cfg.make_method_cfg()
            model = switching.build_context_model(cfg, device, context_dim=5)
            state = pc.initialize_pc_train_state(model, method)
            candidate, fast_state = deepcopy((model, state))
            reference_log, fast_log = [], []
            for i in range(12):
                x = torch.randn(64, 789, device=device)
                x[:, -5:] = torch.eye(5, device=device)[i % 5]
                y = torch.randint(0, 10, (64,), device=device)
                baseline = pc.pc_train_batch(model, x, y, method, state)
                result = batch(candidate, x, y, method, fast_state)
                check_batch(model, baseline, candidate, result)
                reference_log.append(engine._compact_batch_metrics_for_memory(baseline[2]))
                fast_log.append(engine._compact_batch_metrics_for_memory(result[2]))
                state, fast_state = baseline[-1], result[-1]
            self.assertEqual(pickle.dumps(reference_log), pickle.dumps(fast_log))

    def test_pruning_and_cross_resume(self):
        train.set_seed(5)
        cfg = train.Config(seed=5, device=device.type, hidden_dims=(16, 16, 12))
        method = cfg.make_method_cfg()
        model = train.build_model(cfg, device)
        state = pc.initialize_pc_train_state(model, method)
        candidate, fast_state = deepcopy((model, state))
        batch = TrainBatch(pc)
        removals = 0
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for i in range(42):
                size = 32 if i in (9, 41) else 64
                x = torch.randn(size, 784, device=device)
                y = torch.randint(0, 10, (size,), device=device)
                rng = checkpointing._capture_rng_state()
                baseline = pc.pc_train_batch(model, x, y, method, state)
                result = batch(candidate, x, y, method, fast_state)
                check_batch(model, baseline, candidate, result)
                check_bits(rng, checkpointing._capture_rng_state(), "RNG")
                state, fast_state = baseline[-1], result[-1]
                removals += sum(result[2]["phago_num_newly_pruned_layers"])
                if i not in (34, 36):
                    continue
                # Cross the pruning boundary in both directions. Keep the
                # uninterrupted vendor trajectory as an independent oracle.
                source, saved = (model, state) if i == 34 else (candidate, fast_state)
                file = checkpointing.save_training_checkpoint(
                    path, epoch=i, elapsed_time_seconds=1.0, training_finished=False, stop_reason=None,
                    model=source, bp_optimizer=None, pc_state=saved, early_stop_state=train.EarlyStoppingState(),
                    metrics_logging=[{"epoch": i}], method_metrics=[result[2]],
                )
                snapshot = file.read_bytes()
                draw, order = random.random(), torch.randperm(64)
                candidate = train.build_model(cfg, device)
                restored = checkpointing.load_training_checkpoint(path, model=candidate, bp_optimizer=None, device=device)
                check_bits(rng, checkpointing._capture_rng_state(), "restored RNG")
                check_bits((draw, order), (random.random(), torch.randperm(64)), "next shuffle")
                check_bits(result[2], restored["method_metrics"][0], "restored metrics")
                fast_state = restored["pc_state"]
                check_bits(saved, fast_state, "restored state")
                self.assertEqual(file.read_bytes(), snapshot)
                batch = TrainBatch(pc) if i == 34 else pc.pc_train_batch
            self.assertGreater(removals, 0)

    def test_loader_order_rng_and_stream(self):
        data = TensorDataset(torch.arange(100, dtype=torch.float32).reshape(25, 4), torch.arange(25))
        # The stages use two loader processes; the first pass must draw the same seeds as the original.
        for shuffle, workers in ((False, 0), (True, 0), (False, 2), (True, 2)):
            original = DataLoader(data, batch_size=8, shuffle=shuffle, num_workers=workers)
            cached = CachedLoader(data, batch_size=8, shuffle=shuffle, num_workers=workers)
            for _ in range(3):
                before = torch.get_rng_state()
                expected = list(original)
                after = torch.get_rng_state()
                torch.set_rng_state(before)
                check_bits(expected, [list(pair) for pair in cached], "minibatches")
                check_bits(after, torch.get_rng_state(), "sampler RNG")
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "original.csv", Path(tmp) / "fast.csv"
            stream = Diagnostics(engine)
            try:
                for i in range(3):
                    args = dict(epoch=1, step=i + 1, batch_metrics={
                        "weight_rms_layers": [0.123, float("nan"), -0.0],
                        "phago_num_newly_pruned_layers": [0, 1, 0],
                    })
                    engine._append_layer_diagnostics_csv(a, **args)
                    stream(b, **args)
                    self.assertEqual(a.read_bytes(), b.read_bytes())
            finally:
                stream.close()

    def test_clean_lookup_covers_every_input_byte(self):
        data = datasets.MNIST.__new__(datasets.MNIST)
        data.data = torch.arange(3 * 784).to(torch.uint8).reshape(3, 28, 28)
        data.targets = torch.tensor([8, 2, 0])
        data.transform = transforms.Compose((transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))))
        data.target_transform = None
        original = DataLoader(data, batch_size=2)
        cached = CachedLoader(data, batch_size=2)
        check_bits(list(original), [list(pair) for pair in cached], "all byte values")

    def test_general_neighbourhoods_baselines_and_dynamics(self):
        # The protocols use radius 1 and learned baselines; the reductions are written for any radius.
        cases = [dict(astro_controller_state_coupling_radius=2, astro_controller_leak_radius=3),
                 dict(astro_controller_state_coupling_radius=3, astro_controller_leak_radius=2,
                      astro_controller_leak_baseline=0.0),
                 dict(astro_controller_leak_baseline=0.0), dict(astro_controller_dynamics="legacy_gain"),
                 dict(astro_controller_dynamics="passive_slow_gain"), dict(astro_controller_warmup_steps=40),
                 dict(astro_controller_update_period_steps=0), dict(astro_controller_update_period_steps=17),
                 dict(pc_frac_memory_len=0), dict(pc_frac_normalize=False, pc_frac_rho=0.5)]
        for overrides in cases:
            with self.subTest(**overrides):
                self.assertGreater(paired(small(**overrides), 40)[1], 0)
        events, _ = paired(small(), 40, sizes=(64, 1, 33, 2, 17))
        self.assertGreater(events, 0)

    def test_models_sharing_one_batch_callable(self):
        # Interleaved updates must never reuse another state's controller values.
        shared = TrainBatch(pc)
        generator = torch.Generator().manual_seed(7)
        runs = []
        for cfg in (small(seed=1), small(seed=2, astro_controller_leak_baseline=0.0)):
            train.set_seed(cfg.seed)
            method = cfg.make_method_cfg()
            model = train.build_model(cfg, device)
            state = pc.initialize_pc_train_state(model, method)
            runs.append([method, model, state, *deepcopy((model, state))])
        for i in range(60):
            run = runs[i % 2 if i < 30 else int(torch.randint(0, 2, (1,), generator=generator))]
            method, model, state, candidate, fast_state = run
            x = torch.randn(64, 2, generator=generator).to(device)
            y = torch.randint(0, 2, (64,), generator=generator).to(device)
            expected = pc.pc_train_batch(model, x, y, method, state)
            actual = shared(candidate, x, y, method, fast_state)
            check_batch(model, expected, candidate, actual)
            run[2], run[4] = expected[-1], actual[-1]

    def test_worker_requires_a_receipt_outside_validation(self):
        from reproduction.experiments import worker

        uncertified = type(sys)("validation")
        uncertified.resolve = lambda: dict(implementation="original", reason="no validation receipt")
        argv = ["worker.py", str(VENDOR / "exp_fgsm.py"), "--help"]
        with patch.dict(sys.modules, validation=uncertified), patch.object(sys, "argv", argv), \
                patch.object(sys, "path", list(sys.path)):
            with self.assertRaisesRegex(SystemExit, "not certified here: no validation receipt"):
                worker.main()
        with patch.object(sys, "argv", ["worker.py", str(VENDOR / "train.py")]), \
                patch.object(sys, "path", list(sys.path)):
            with self.assertRaisesRegex(ValueError, "Not a supported"):
                worker.main()


if __name__ == "__main__":
    unittest.main(argv=[arg for arg in sys.argv if arg != "--cuda"])
