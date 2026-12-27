"""Cross-process checks for the package boundary. No GPU, downloads or training runs."""

from collections import deque
from dataclasses import asdict, is_dataclass, replace
import hashlib
import json
import pickle
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from astropc.core import engine, training
from astropc.core.config import Config
from astropc.core.early_stopping import EarlyStoppingState
from astropc.core.memory import FractionalPlasticityState
from astropc.core.pc import pc_train_batch
from astropc.registry import TESTING, VENDOR
from astropc.utils.checkpointing import load_training_checkpoint
from test_reference import CPU, X, Y, example


class CheckpointTests(unittest.TestCase):
    def assert_exact(self, left, right):
        if is_dataclass(left):
            self.assert_exact(asdict(left), asdict(right))
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_exact(left[key], right[key])
        elif isinstance(left, (list, tuple, deque)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_exact(a, b)
        elif isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        else:
            self.assertEqual(left, right)

    def test_mid_epoch_drift_resume(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        cfg = Config(device="cpu", num_workers=0, train_size=12, test_size=4, batch_size=4,
                     epochs=3, hidden_dims=(4, 4), pc_infer_steps=3, astro_controller_update_period_steps=3,
                     pc_drift_drive_log_every=2, pc_drift_drive_max_updates=3)
        calls = 0

        def interrupt(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 6:
                raise KeyboardInterrupt
            return pc_train_batch(*args, **kwargs)

        with TemporaryDirectory() as tmp, patch("builtins.print"):
            training.main(cfg, "continuous", False, tmp)
            with patch.object(engine, "pc_train_batch", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
                training.main(cfg, "resumed", False, tmp)
            with self.assertRaisesRegex(ValueError, "inconsistent pc_drift_drive_log_every"):
                training.main(replace(cfg, pc_drift_drive_log_every=3), "resumed", False, tmp)
            training.main(cfg, "resumed", False, tmp)
            left, right = Path(tmp) / "continuous", Path(tmp) / "resumed"
            checkpoints = [torch.load(p / "checkpoints/checkpoint_last.pt", map_location=CPU, weights_only=False)
                           for p in (left, right)]
            for state in checkpoints:
                del state["saved_at"], state["elapsed_time_seconds"]
                self.assertTrue(state["phago_state"])
                self.assertEqual(state["pc_state"].drift_log_step, 9)
            self.assert_exact(*checkpoints)
            for file in ("metrics.csv", "diagnostics/layer_internal_diagnostics_stream.csv", "pc_drive_log_stream.pkl"):
                self.assertEqual((left / file).read_bytes(), (right / file).read_bytes(), file)

    def test_drift_preserves_committed_prefix_and_rejects_short_log(self):
        cfg = Config(pc_drift_drive_log_every=3, pc_drift_drive_max_updates=2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "drift.pkl"
            prefix = pickle.dumps(1) + pickle.dumps(2)
            path.write_bytes(prefix + b"\x80")
            training._trim_drift_log(path, 15, cfg)
            self.assertEqual(path.read_bytes(), prefix)
            path.write_bytes(prefix[:-1])
            with self.assertRaisesRegex(ValueError, "committed drift record"):
                training._trim_drift_log(path, 4, cfg)
            self.assertEqual(path.read_bytes(), prefix[:-1])
            training._trim_drift_log(path, 0, cfg)
            self.assertEqual(path.read_bytes(), b"")

    def test_vendor_numerics(self):
        tests = Path(__file__).resolve().parent
        subprocess.run([sys.executable, "-B", "-m", "unittest", "discover",
                        "-s", str(tests), "-p", "test_reference.py"], cwd=VENDOR, check=True)

    def test_frozen_sources(self):
        manifest = TESTING / "statistics/replicate/upstream_sha256.json"
        hashes = json.loads(manifest.read_bytes())
        self.assertEqual({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in VENDOR.glob("*.py")}, hashes)

    @torch.no_grad()
    def test_resume_vendor_checkpoint(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        writer = """
import runpy, sys
from dataclasses import asdict
globals().update(runpy.run_path(sys.argv[1]))
random.seed(17)
model, pc, state = example(True)
with torch.no_grad():
    _, _, metrics, state = pc_train_batch(model, X, Y, pc, state)
    model.phago[0].alive_mask[0, 1] = False
    save_training_checkpoint(
        sys.argv[2], epoch=1, elapsed_time_seconds=1., training_finished=False,
        stop_reason=None, model=model, bp_optimizer=None, pc_state=state,
        early_stop_state=EarlyStoppingState(best_metric=.75), metrics_logging=[{"epoch": 1}],
        method_metrics=[metrics])
    order = torch.randperm(len(Y))
    loss, correct, metrics, state = pc_train_batch(model, X[order], Y[order], pc, state)
    masks = {i: p.state_dict() for i, p in model.phago.items()}
    torch.save((order, random.random(), model.state_dict(), masks, asdict(state), loss, correct, metrics),
               Path(sys.argv[2]) / "next.pt")
"""
        with TemporaryDirectory(prefix="flat checkpoint ") as tmp:
            oracle = Path(__file__).resolve().with_name("test_reference.py")
            subprocess.run([sys.executable, "-B", "-c", writer, str(oracle), tmp], cwd=VENDOR, check=True)
            order, draw, expected, masks, internal, *output = torch.load(
                Path(tmp) / "next.pt", map_location=CPU, weights_only=False)
            model, pc, _ = example(True)
            saved = load_training_checkpoint(tmp, model=model, bp_optimizer=None, device=CPU)
            self.assertEqual(saved["early_stop_state"], EarlyStoppingState(best_metric=.75))
            state = saved["pc_state"]
            self.assertIsInstance(state.plasticity_state, FractionalPlasticityState)
            self.assertIsNotNone(state.astro_controller_state)
            self.assertFalse(model.phago[0].alive_mask[0, 1])
            self.assertEqual(random.random(), draw)
            self.assertTrue(torch.equal(torch.randperm(len(Y)), order))
            loss, correct, metrics, state = pc_train_batch(model, X[order], Y[order], pc, state)
            self.assert_exact(model.state_dict(), expected)
            self.assert_exact({i: p.state_dict() for i, p in model.phago.items()}, masks)
            actual = asdict(state)
            del actual["drift_log_step"]  # Absent from the flat vendor state.
            self.assert_exact(actual, internal)
            self.assert_exact([loss, correct, metrics], output)
