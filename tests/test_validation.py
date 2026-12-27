"""Receipts, implementation selection and output comparison, without training or CUDA."""

from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from reproduction.experiments import validation


def receipt(*, cuda=True, full=False) -> dict:
    fp: dict = dict(schema=1, optimized_sha256="a" * 64, vendor_manifest_sha256="b" * 64,
                    python="3.10.20", system="Linux", machine="x86_64", cpu="CPU", torch="2.6.0",
                    torchvision="0.21.0", numpy="2.2.6", pillow="12.2.0", torch_cuda=None,
                    cuda_driver=None, cudnn=None, gpu=None)
    devices = ["cpu"]
    stages = ["clean2000-cpu", "switch512-cpu"]
    if cuda:
        fp.update(torch_cuda="12.8", cuda_driver="621.47", cudnn=92000,
                  gpu=dict(name="GPU", capability=[8, 9], multiprocessors=36, memory=16000000000))
        devices.append("cuda")
        stages.extend(("static-1-epoch-cuda", "fgsm-cuda", "switch-1024-cuda"))
    if full:
        stages.append("clean60000-cpu")
    checks: list[dict] = [dict(name=f"unit-{device}", passed=True, seconds=1.0) for device in devices]
    for stage in ("static50", "switch60000"):
        rows = [dict(variant=name, updates=48 if cuda else 24, removals=0) for name in validation.SEVEN]
        checks.append(dict(name=f"batches-{stage}-{devices[-1]}", passed=True, variants=rows))
    checks.extend(dict(name=name, passed=True, original_seconds=2.0, optimized_seconds=1.0,
                       equivalent={}, summary="(3 files: 3 identical, 0 equivalent; 2.0 s -> 1.0 s, 2.00x)")
                  for name in stages)
    return dict(schema=1, fingerprint=fp, fingerprint_id=validation.fingerprint_id(fp), passed=True,
                level="full" if full else "standard", created="2026-12-22T18:26:54+00:00",
                devices=devices, seed=5, checks=checks)


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.record = receipt()
        self.fp = self.record["fingerprint"]
        self.path = self.root / f"{self.record['fingerprint_id']}.json"
        for name, value in (("RECEIPTS", self.root), ("fingerprint", lambda: self.fp)):
            patcher = patch.object(validation, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write(self, record):
        self.path.write_text(json.dumps(record), encoding="utf-8")

    def test_receipt_selects_optimized_only_for_the_same_environment(self):
        self.assertEqual(validation.resolve()["implementation"], "original")
        self.write(self.record)
        self.assertEqual(validation.resolve()["implementation"], "optimized")
        self.assertEqual(validation.resolve(original=True)["implementation"], "original")
        self.assertEqual(validation.resolve(testing=self.root)["implementation"], "original")
        for changed in (dict(self.fp, torch="2.6.1"), dict(self.fp, optimized_sha256="b" * 64)):
            self.write(dict(self.record, fingerprint=changed))
            self.assertEqual(validation.resolve()["implementation"], "original")
        with patch.object(validation, "fingerprint", side_effect=ImportError("torch")):
            self.assertIn("not inspectable", validation.resolve()["reason"])

    def test_passed_is_not_a_certificate_without_scope_and_proofs(self):
        self.write(dict(fingerprint=self.fp, passed=True, created="now"))
        self.assertEqual(validation.resolve()["implementation"], "original")
        checks = self.record["checks"]
        for change in (dict(passed=1), dict(schema=2), dict(fingerprint_id="0" * 16),
                       dict(created=None), dict(devices=["cpu"]), dict(level="quick"), dict(level="full"),
                       dict(checks=[]), dict(checks=checks[:-1]), dict(checks=checks[1:] + [checks[-1]]),
                       dict(checks=[dict(name=check["name"], passed=True) for check in checks])):
            with self.subTest(change=change.keys()):
                self.write(dict(self.record, **change))
                self.assertEqual(validation.resolve()["implementation"], "original")
        for index, change in ((0, dict(passed=False)), (1, dict(error="failed")), (2, dict(variants=[])),
                              (3, dict(variants=checks[3]["variants"][:1] * 7)), (-1, dict(summary=None)),
                              (-1, dict(summary="(0 files: 0 identical, 0 equivalent; 1 s -> 1 s)"))):
            with self.subTest(index=index, change=change.keys()):
                record = deepcopy(self.record)
                record["checks"][index].update(change)
                self.write(record)
                self.assertEqual(validation.resolve()["implementation"], "original")

    def test_cpu_full_receipt_needs_full_stage_and_all_batch_updates(self):
        record = receipt(cuda=False, full=True)
        self.path = self.root / f"{record['fingerprint_id']}.json"
        record["checks"][-1].update(identical=["metrics.csv"], summary=None)
        self.write(record)
        fp = record["fingerprint"]
        self.assertEqual(validation.receipt_for(fp), record)
        self.write(dict(record, checks=record["checks"][:-1]))
        self.assertIsNone(validation.receipt_for(fp))
        record["checks"][1]["variants"][0]["updates"] = 1
        self.write(record)
        self.assertIsNone(validation.receipt_for(fp))

    def test_recorded_environment_is_bound_to_local_proof_not_current_machine(self):
        env = dict(validation.environment_summary(self.fp), mnist_worker="optimized",
                   mnist_validation=self.record["fingerprint_id"], optimized_sha256=self.fp["optimized_sha256"])
        with self.assertRaises(ValueError):
            validation.verify_recorded_environment(env)
        self.write(self.record)
        original = self.path.read_bytes()
        with patch.object(validation, "fingerprint", side_effect=AssertionError), \
                patch.object(validation, "source_digest", side_effect=AssertionError):
            for worker in ("optimized", "fast-fp32"):
                self.assertIsNone(validation.verify_recorded_environment(dict(env, mnist_worker=worker)))
            for field in (*validation.ENVIRONMENT, "mnist_worker", "mnist_validation", "optimized_sha256"):
                for bad in (dict(env, **{field: "different"}), {k: v for k, v in env.items() if k != field}):
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        validation.verify_recorded_environment(bad)
            with patch.object(Path, "read_text", side_effect=AssertionError):
                for bad_id in ("..\\other", "A" * 16, "f" * 17, None, []):
                    with self.assertRaises(ValueError):
                        validation.verify_recorded_environment(dict(env, mnist_validation=bad_id))
        self.assertEqual(self.path.read_bytes(), original)
        for changes in (dict(checks=[]), dict(fingerprint=dict(self.fp, cpu="Other CPU"))):
            self.write(dict(self.record, **changes))
            with self.assertRaises(ValueError):
                validation.verify_recorded_environment(env)

    def validate(self, checks, *flags):
        with patch("astropc.datasets.prepare_mnist"), patch.object(validation, "Suite") as suite, \
                redirect_stdout(StringIO()):
            suite.return_value.checks = checks
            return validation.main(["run", "--scratch", str(self.root / "scratch"), *flags])

    def test_authoritative_failure_preserves_but_deselects_previous_receipt(self):
        self.write(self.record)
        previous = self.path.read_bytes()
        self.assertNotEqual(self.validate(self.record["checks"], "--full"), 0)
        self.assertEqual(validation.resolve()["implementation"], "original")
        self.assertIn(previous, [path.read_bytes() for path in self.root.glob("*.json")])
        self.assertEqual(self.validate(self.record["checks"]), 0)
        self.assertEqual(validation.resolve()["implementation"], "optimized")
        self.record["checks"][0]["passed"] = False
        self.assertNotEqual(self.validate(self.record["checks"]), 0)
        self.assertEqual(validation.resolve()["implementation"], "original")

    def test_interrupted_revalidation_cannot_fall_back_to_stale_approval(self):
        self.write(self.record)
        with patch("astropc.datasets.prepare_mnist", side_effect=RuntimeError("interrupted")), \
                redirect_stdout(StringIO()), self.assertRaisesRegex(RuntimeError, "interrupted"):
            validation.main(["run", "--scratch", str(self.root / "scratch")])
        self.assertEqual(validation.resolve()["implementation"], "original")

    def test_quick_is_diagnostic_only(self):
        checks = self.record["checks"][:4]
        self.assertEqual(self.validate(checks, "--quick"), 0)
        self.assertEqual(validation.resolve()["implementation"], "original")
        self.write(self.record)
        previous = self.path.read_bytes()
        checks[0]["passed"] = False
        self.assertNotEqual(self.validate(checks, "--quick"), 0)
        self.assertEqual(self.path.read_bytes(), previous)

    def test_skipped_replay_does_not_prove_success_or_original_worker(self):
        with patch("astropc.datasets.prepare_mnist", side_effect=AssertionError), \
                patch("reproduction.experiments.run_experiments.accepted_attempt", return_value=self.root), \
                patch.object(validation, "task_environment", return_value={}), \
                patch.object(validation, "run_stage", side_effect=AssertionError), redirect_stdout(StringIO()):
            code = validation.main(["replay", "--queue", str(self.root), "--tasks", "clean2000-seed05",
                                    "--scratch", str(self.root)])
        self.assertNotEqual(code, 0)
        report = json.loads(next(self.root.glob("*/replay-report.json")).read_text(encoding="utf-8"))
        self.assertEqual(report["tasks"]["clean2000-seed05"]["reference_implementation"], "unknown")

    def test_replay_of_one_matching_file_can_pass(self):
        def stage(_command, attempt, **_):
            (attempt / "data").mkdir(parents=True)
            (attempt / "data" / "metrics.csv").write_text("epoch\n1\n", encoding="utf-8")
            return 1.0

        stage([], self.root)
        with patch("astropc.datasets.prepare_mnist"), \
                patch("reproduction.experiments.run_experiments.accepted_attempt", return_value=self.root), \
                patch.object(validation, "task_environment", return_value=validation.environment_summary(self.fp)), \
                patch.object(validation, "run_stage", side_effect=stage), redirect_stdout(StringIO()):
            code = validation.main(["replay", "--queue", str(self.root), "--tasks", "clean2000-seed05",
                                    "--scratch", str(self.root)])
        self.assertEqual(code, 0)

    def test_empty_trees_are_not_a_comparison(self):
        self.assertFalse(validation.compare_tree(self.root, self.root)["passed"])


class ValidationTests(unittest.TestCase):
    def test_source_digest_ignores_line_endings_only(self):
        with TemporaryDirectory(dir=".") as tmp:
            files = [Path(tmp) / "optimized_pc.py", Path(tmp) / "worker.py"]
            for file in files:
                file.write_bytes(b"x = 1\ny = 2\n")
            with patch.object(validation, "OPTIMIZED", files):
                lf = validation.source_digest()
                files[0].write_bytes(b"x = 1\r\ny = 2\r\n")
                self.assertEqual(validation.source_digest(), lf)
                files[0].write_bytes(b"x = 1\ny = 3\n")
                self.assertNotEqual(validation.source_digest(), lf)

    @unittest.skipUnless(find_spec("numpy") and find_spec("torch"), "Requires NumPy and PyTorch")
    def test_tree_comparison_accepts_only_declared_differences(self):
        import numpy as np
        import torch

        with TemporaryDirectory(dir=".") as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            for root, (elapsed, sharing) in ((a, (1.0, True)), (b, (2.0, False))):
                (root / "runs").mkdir(parents=True)
                (root / "metrics.csv").write_text("epoch,loss\n1,0.5\n")
                (root / "runs" / "status.json").write_text(json.dumps(dict(status="completed", elapsed_time_seconds=elapsed)))
                key = "loss"
                records = [{key: 0.5}, {key: 0.25}] if sharing else [{"".join("loss"): 0.5}, {"".join("loss"): 0.25}]
                (root / "metrics.pkl").write_bytes(pickle.dumps(records))
                np.savez_compressed(root / "trace.npz", gains=np.arange(3, dtype=np.float32))
                torch.save(dict(model=torch.ones(2), saved_at=str(elapsed), elapsed_time_seconds=elapsed),
                           root / "runs" / "checkpoint_last.pt")
            report = validation.compare_tree(a, b)
            self.assertTrue(report["passed"], report)
            self.assertIn("metrics.csv", report["identical"])
            self.assertEqual(set(report["equivalent"]) & {"runs/status.json", "runs/checkpoint_last.pt"},
                             {"runs/status.json", "runs/checkpoint_last.pt"})
            # A scientific value, a missing file or an unexpected file are always failures.
            (b / "metrics.csv").write_text("epoch,loss\n1,0.50000001\n")
            (b / "trace.npz").unlink()
            (b / "extra.csv").write_text("x\n")
            torch.save(dict(model=torch.tensor([1.0, -0.0]), saved_at="x", elapsed_time_seconds=3.0),
                       b / "runs" / "checkpoint_last.pt")
            report = validation.compare_tree(a, b)
            self.assertFalse(report["passed"])
            self.assertEqual(set(report["mismatch"]), {"metrics.csv", "runs/checkpoint_last.pt"})
            self.assertEqual((report["missing"], report["extra"]), (["trace.npz"], ["extra.csv"]))


if __name__ == "__main__":
    unittest.main()
