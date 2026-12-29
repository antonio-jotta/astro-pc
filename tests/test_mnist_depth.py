"""MNIST depth: synthetic measurements and CPU sampler replay, never model training."""

from argparse import Namespace
from array import array
from collections import Counter, deque
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
import csv
from dataclasses import is_dataclass
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
import json
import math
import os
from pathlib import Path
import shutil
from statistics import stdev
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from astropc import cli, divergence, mnist_depth as depth
from astropc.analysis import mnist_depth as analysis
from astropc.plans import Plan
from astropc.registry import REGISTRY
from reproduction.experiments import depth_mnist as trainer, records, run_experiments as queue, validation


def options(**overrides):
    fields = dict(report=False, resume=False, plan=True, device=None, workers=None, original=False,
                  repeat_diverged=False)
    fields.update(overrides)
    return Namespace(**fields)


def orders(seed):
    return [depth.fingerprint((seed, i)) for i in range(1, 51)]


def hardware() -> dict:
    return dict(schema=1, python="3.10", system="Linux", machine="x86_64", cpu="CPU",
                optimized_sha256=validation.source_digest(), vendor_manifest_sha256=records.digest(validation.MANIFEST),
                torch="2.6", torchvision="0.21", numpy="2.2", pillow="11",
                torch_cuda=None, cuda_driver=None, cudnn=None, gpu=None)


def fixture(job):
    cfg = records.reference_config(job.model, "static50")
    cfg.update(seed=job.seed, epochs=50, device="cpu", num_workers=0, pin_memory=False,
               hidden_dims=None if job.depth == 4 else list(job.hidden))
    effect = (job.seed + 1) / 100 if job.model == "full_astro_pc" else 0.0
    rows = []
    for epoch in range(1, 51):
        row = dict(epoch=epoch, seed=job.seed, dataset="mnist", method="pc", failed=0,
                   imputed_after_failure=0, failure_reason="", epoch_mean_dW_rms=0.001,
                   train_loss=1 - epoch / 100, train_acc=0.75, test_loss=0.4 - effect, test_acc=0.7 + effect)
        for key in ("pc_frac_memory_len", "pc_frac_rho", "astro_controller_enabled",
                    "astro_controller_update_period_steps", "astro_controller_dynamics",
                    "astro_controller_state_coupling_strength"):
            row[key] = cfg[key]
        for key in ("astro_controller_state_coupling_enabled", "astro_controller_leak_enabled", "phago_enabled"):
            row[key] = int(cfg[key])
        rows.append({key: str(value) for key, value in row.items()})
    return cfg, rows


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class StudyCase(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(prefix="astro-mnist-depth-")
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name)
        self.out = self.base / "study"


class DepthTests(StudyCase):
    def setUp(self):
        super().setUp()
        reference = {s: (depth.fingerprint((4, s)), sha256("".join(orders(s)).encode()).hexdigest())
                     for s in depth.SEEDS}
        self.replace(depth, "REFERENCE", reference)

    def replace(self, module, name, value):
        patcher = patch.object(module, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def plan(self, depths=depth.DEPTHS, seeds=depth.SEEDS, models=depth.MODELS, **kwargs):
        plan = Plan(REGISTRY["depth"], self.out, seeds, models)
        depth.configure(plan, options(**kwargs), depths)
        return plan

    def native(self, job, *, partial=False):
        folder = job.folder(self.out)
        folder.mkdir(parents=True)
        cfg, rows = fixture(job)
        depth.write_json(folder / "config.json", cfg)
        proof = depth.identity(job, cfg, depth.fingerprint((job.depth, job.seed)), hardware(), "original",
                               depth.trainer_digest())
        hashes = orders(job.seed)[:1 if partial else 50]
        proof.update(epochs=len(hashes), updates=len(hashes) * 938, orders=hashes, order_sha256=hashes[-1],
                     finished=not partial, checkpoint_sha256="e" * 64)
        status = dict(run_name=job.key, seed=job.seed, method="pc", dataset="mnist",
                      last_completed_epoch=len(hashes), status="interrupted" if partial else "completed",
                      stop_reason="KeyboardInterrupt" if partial else "max_epochs_reached")
        depth.write_json(folder / "status.json", status)
        if partial:
            checkpoint = depth.checkpoint(folder)
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(b"checkpoint with weights, masks and RNG")
            proof["checkpoint_sha256"] = records.digest(checkpoint)
            depth.write_json(folder / "checkpoint.json", proof)
        else:
            analysis.write_csv(folder / "metrics.csv", rows)
            proof["metrics_sha256"] = depth.fingerprint(rows)
            depth.write_json(folder / "result.json", proof)
        return folder

    def diverged(self, job, epoch, *, batch=None, phase="evaluation", metric="test_loss", kind="nan"):
        """What the trainer leaves after a terminal divergence: valid prefix, last checkpoint, record."""
        folder = job.folder(self.out)
        folder.mkdir(parents=True)
        cfg, rows = fixture(job)
        depth.write_json(folder / "config.json", cfg)
        info = depth.identity(job, cfg, depth.fingerprint((job.depth, job.seed)), hardware(), "original",
                              depth.trainer_digest())
        last, hashes = epoch - 1, orders(job.seed)[:epoch]
        kept = None
        if last:
            analysis.write_csv(folder / "metrics.csv", rows[:last])
            path = depth.checkpoint(folder)
            path.parent.mkdir()
            path.write_bytes(b"last valid weights, masks and RNG")
            kept = dict(epochs=last, sha256=records.digest(path))
            depth.write_json(folder / "checkpoint.json", dict(
                info, epochs=last, updates=last * 938, orders=hashes[:last], order_sha256=hashes[last - 1],
                checkpoint_sha256=kept["sha256"], finished=False))
        depth.write_json(folder / "status.json", dict(
            run_name=job.key, seed=job.seed, method="pc", dataset="mnist", status=divergence.STATUS,
            last_completed_epoch=last, stop_reason=f"Divergence: {metric}"))
        depth.write_json(folder / divergence.RECORD, dict(
            info, status=divergence.STATUS, model=job.model, seed=job.seed, depth=job.depth,
            hidden=list(job.hidden), device=cfg["device"], epoch=epoch, batch=batch, batches=938, phase=phase,
            metric=metric, kind=kind, observed={metric: kind}, last_valid_epoch=last, orders=hashes,
            metrics_sha256=depth.fingerprint(rows[:last]), checkpoint=kept, diagnostics={},
            recorded_at="2026-01-01T00:00:00+00:00"))
        return folder

    def test_read_only_plan_reuses_only_completed_local_runs(self):
        jobs = depth.grid((4,), (0, 1), depth.MODELS)
        with depth.study_lock(self.out):
            for job in jobs:
                self.native(job)
        before = {p: p.read_bytes() for p in self.out.rglob("*") if p.is_file()}
        with patch.dict(sys.modules, {"torch": None, "torchvision": None}), \
                patch.object(validation, "fingerprint", side_effect=AssertionError), \
                patch("subprocess.run", side_effect=AssertionError):
            plan = self.plan(device="cpu", original=True, workers=0)
            self.assertFalse(plan.blockers)
            self.assertEqual(len(plan.tasks), 200)
            self.assertEqual({k for k, v in plan.tasks.items() if v == "completed"}, {j.key for j in jobs})
            self.assertEqual(len(plan.commands), 200 - len(jobs))
            self.assertTrue(all(c[1] == depth.TRAINER and "--original" in c and c[c.index("--workers") + 1] == "0"
                                for c in plan.commands))
            self.assertFalse(self.plan((4,), (0, 1)).commands)
        self.assertEqual(before, {p: p.read_bytes() for p in self.out.rglob("*") if p.is_file()})

    def test_optimized_curve_requires_the_current_worker_digest(self):
        job = depth.Run(4, 0, depth.MODELS[0])
        cfg, _ = fixture(job)
        fp = hardware()
        receipt = dict(fingerprint=fp, level="standard", passed=True)
        with patch.object(validation, "receipt_for", return_value=receipt), \
                patch.object(validation, "_complete_report", return_value=True):
            info = depth.identity(job, cfg, depth.REFERENCE[0][0], fp, "optimized", depth.trainer_digest())
            depth.check_identity(job, cfg, info)
            with patch.object(validation, "source_digest", return_value="b" * 64):
                with self.assertRaisesRegex(ValueError, "validation receipt"):
                    depth.check_identity(job, cfg, info)

    def test_incompatible_depth_results_block_training_and_reporting(self):
        job = depth.Run(4, 5, depth.MODELS[0])
        with depth.study_lock(self.out):
            path = self.native(job) / "result.json"
        original = records.read_record(path)
        for changes in (dict(source="external"), dict(script_sha256="b" * 64), dict(finished=False),
                        dict(checkpoint_sha256=""), dict(init_sha256="a" * 64), dict(updates=46899)):
            depth.write_json(path, dict(original, **changes))
            for report in (False, True):
                with self.subTest(changes=changes, report=report):
                    plan = self.plan((4,), (5,), report=report)
                    self.assertTrue(plan.blockers)
                    self.assertFalse(plan.commands)

    def test_complete_grid_zero_training_and_paired_sample_sd(self):
        with depth.study_lock(self.out):
            for job in depth.grid(depth.DEPTHS, depth.SEEDS, depth.MODELS):
                self.native(job)
        plan = self.plan()
        self.assertFalse(plan.blockers or plan.commands)
        self.assertEqual(list(plan.tasks.values()).count("completed"), 200)
        with patch.dict(sys.modules, {"torch": None}), redirect_stdout(StringIO()):
            report = self.plan(report=True)
            self.assertEqual([cmd[1] for cmd in report.commands], [depth.ANALYSIS])
            analysis.main(report.commands[0][2:])
        curves, runs, pairs, summary = [table(self.out / f"{f}.csv") for f in ("curves", "runs", "pairs", "summary")]
        self.assertEqual(list(map(len, (curves, runs, pairs, summary))), [10000, 200, 100, 4])
        self.assertTrue(all(row["n_pairs"] == "25" and not row["missing_seeds"] for row in summary))
        self.assertEqual((curves[0]["updates"], curves[49]["updates"]), ("938", "46900"))
        self.assertEqual((runs[0]["online_train_ce"], runs[0]["frozen_test_ce"]), ("0.5", "0.4"))
        self.assertAlmostEqual(float(pairs[0]["delta_frozen_test_acc_pp"]), 1)
        self.assertAlmostEqual(float(summary[0]["delta_frozen_test_ce_mean"]), -0.13)
        self.assertAlmostEqual(float(summary[0]["delta_frozen_test_acc_pp_sd"]), stdev(range(1, 26)))

    def test_depth_grid_rejects_missing_duplicate_or_imputed_outcomes(self):
        path = self.base / "runs.csv"
        jobs = depth.grid(depth.DEPTHS, depth.SEEDS, depth.MODELS)
        rows = [dict(depth=j.depth, model=j.model, seed=j.seed, outcome="completed", test_acc=.8,
                     test_ce=.5, failure_epoch="", failure_batch="") for j in jobs]
        analysis.write_csv(path, rows)
        self.assertEqual(len(analysis.supplied_endpoints(path)), 200)
        for invalid in (rows[:-1], rows + rows[:1], [dict(rows[0], outcome="diverged"), *rows[1:]]):
            analysis.write_csv(path, invalid)
            with self.assertRaises(ValueError):
                analysis.supplied_endpoints(path)

    def test_depth_paired_outcomes_include_divergences(self):
        from contextlib import redirect_stdout

        jobs = depth.grid((8,), depth.SEEDS, depth.MODELS)
        data = {j: (None if j.seed in (0, 1) or j.seed in ((2, 3, 4, 5) if j.model == depth.MODELS[0]
                                                          else (6,)) else (.8, .5)) for j in jobs}
        self.out.mkdir()
        with redirect_stdout(StringIO()):
            analysis.write_s9(self.out, data, jobs)
        self.assertEqual([int(r["complete_pairs"]) for r in table(self.out / "table_s9.csv")], [18, 18])
        test = records.read_record(self.out / "mcnemar.json")
        self.assertEqual((test["discordant"], test["exact_two_sided_p"]), (5, .375))

    def test_local_s9_never_fills_missing_or_interrupted_runs_from_paper(self):
        with depth.study_lock(self.out):
            for seed in range(7):
                pc, astro = depth.grid((8,), (seed,), depth.MODELS)
                if seed == 0:
                    self.native(pc)
                else:
                    self.diverged(pc, 1)
                if seed == 4:
                    self.diverged(astro, 2)
                elif seed != 6:
                    self.native(astro, partial=seed == 5)
        argv = ["report", "depth", "--output", str(self.out.resolve()), "--depths", "8", "--seeds", "0-7"]
        args = cli.parser().parse_args(argv)
        args.report = True
        plan = cli.build_plan(REGISTRY["depth"], args)
        self.assertFalse(plan.blockers)
        with redirect_stdout(StringIO()), patch.object(analysis, "supplied_endpoints", side_effect=AssertionError):
            analysis.main(plan.commands[0][2:])
        pc, astro = table(self.out / "table_s9.csv")
        self.assertEqual([r["total"] for r in (pc, astro)], ["5", "5"])
        self.assertEqual((pc["diverged"], astro["diverged"]), ("4", "1"))
        self.assertEqual((astro["complete_pairs"], astro["accuracy_pct_sd"]), ("1", ""))
        self.assertAlmostEqual(float(astro["accuracy_pct_mean"]), 71.0)
        self.assertEqual(records.read_record(self.out / "mcnemar.json"), dict(
            depth=8, paired_seeds=5, both_completed=1, both_diverged=[4], only_pc_diverged=[1, 2, 3],
            only_astro_pc_diverged=[], discordant=3, exact_two_sided_p=0.25))
        self.assertEqual(analysis.exact_mcnemar(0, 0), 1.0)
        self.assertEqual(analysis.exact_mcnemar(2, 2), 1.0)
        self.assertEqual(analysis.exact_mcnemar(1, 4), 0.375)

    def test_incomplete_pair_flagged_not_imputed(self):
        with depth.study_lock(self.out):
            for job in depth.grid((2,), (5,), depth.MODELS):
                self.native(job)
            self.native(depth.Run(2, 6, "pc_K0"))
        plan = self.plan((2,), (5, 6), report=True)
        self.assertIn("Incomplete pairs: 1", " ".join(plan.notes))
        with redirect_stdout(StringIO()):
            analysis.main(plan.commands[0][2:])
        row, = table(self.out / "summary.csv")
        self.assertEqual((row["n_pairs"], row["missing_seeds"], row["delta_frozen_test_ce_sd"]), ("1", "6", ""))
        self.assertEqual(len(table(self.out / "runs.csv")), 3)

    def test_bad_epochs_are_rejected_even_with_updated_file_digest(self):
        job = depth.Run(2, 5, "pc_K0")
        with depth.study_lock(self.out):
            folder = self.native(job)
        proof = records.read_record(folder / "result.json")
        _, original = fixture(job)
        changes = (dict(imputed_after_failure="1"), dict(failed="1"), dict(epoch="2"), dict(train_acc="1.01"),
                   dict(test_loss="-1"), dict(train_loss="nan"), dict(pc_frac_memory_len="2"))
        for rows in [original[:-1], *[[dict(original[0], **change), *original[1:]] for change in changes]]:
            analysis.write_csv(folder / "metrics.csv", rows)
            depth.write_json(folder / "result.json", dict(proof, metrics_sha256=depth.fingerprint(rows)))
            plan = self.plan(report=True)
            self.assertTrue(plan.blockers)
            self.assertFalse(plan.commands)

    def test_mismatched_pair_and_incompatible_policy_block_reuse(self):
        with depth.study_lock(self.out):
            self.native(depth.Run(2, 5, "pc_K0"))
            folder = self.native(depth.Run(2, 5, "full_astro_pc"))
        path = folder / "result.json"
        original = records.read_record(path)
        other = dict(original["hardware"], cpu="Different")
        for change in (dict(init_sha256="b" * 64), dict(protocol=dict(depth.PROTOCOL, order="other")),
                       dict(hardware=other, environment=validation.fingerprint_id(other))):
            depth.write_json(path, dict(original, **change))
            self.assertTrue(self.plan().blockers)

    def test_resume_requires_matching_configuration_checkpoint_and_explicit_consent(self):
        job = depth.Run(6, 5, "full_astro_pc")
        with depth.study_lock(self.out):
            folder = self.native(job, partial=True)
        self.assertTrue(self.plan().blockers)
        self.assertTrue(self.plan(resume=True, device="cuda").blockers)
        self.assertFalse(self.plan(resume=True).blockers)
        path = depth.checkpoint(folder)
        path.write_bytes(b"different weights")
        plan = self.plan(resume=True)
        self.assertFalse(plan.blockers)
        self.assertIn("SHA-256", " ".join(plan.notes))
        self.assertEqual(path.read_bytes(), b"different weights")
        self.assertTrue(self.plan(resume=True, device="cuda").blockers)
        path.unlink()
        plan = self.plan(resume=True)
        self.assertFalse(plan.blockers)
        self.assertIn("without checkpoints", " ".join(plan.notes))
        self.assertTrue((folder / "checkpoint.json").is_file())

    def test_resume_archives_only_the_power_loss_victim_and_plan_is_read_only(self):
        pc, astro = depth.grid((2,), (5,), depth.MODELS)
        with depth.study_lock(self.out):
            complete = self.native(pc)
            broken = self.native(astro, partial=True)
        for filename in ("status.json", "checkpoint.json", "checkpoints/checkpoint_last.pt"):
            path = broken / filename
            path.write_bytes(bytes(path.stat().st_size))

        before, kept, damaged = snapshot(self.out), snapshot(complete), snapshot(broken)
        argv = ["run", "depth", "--depths", "2", "--seeds", "5", "--output", str(self.out)]
        with patch.object(subprocess, "run") as process, redirect_stdout(StringIO()) as log:
            self.assertTrue(self.plan((2,), (5,)).blockers)
            self.assertEqual(cli.main([*argv, "--resume", "--plan"]), 0)
            self.assertIn(astro.key, log.getvalue())
            self.assertIn("checkpoint.json", log.getvalue())
            self.assertEqual(snapshot(self.out), before)
            process.assert_not_called()

            def run(command, **kwargs):
                self.assertEqual(command[command.index("--model") + 1], astro.model)
                self.assertFalse(broken.exists())
                self.native(astro)
                return subprocess.CompletedProcess(command, 0)

            process.side_effect = run
            self.assertEqual(cli.main([*argv, "--resume"]), 0)
            self.assertEqual(cli.main([*argv, "--resume"]), 0)
            process.assert_called_once()
        archive, = broken.parent.glob(f"{astro.key}-interrupted-*")
        self.assertEqual(snapshot(archive), damaged)
        self.assertEqual(snapshot(complete), kept)

    def test_only_damaged_interrupted_files_can_trigger_a_restart(self):
        job = depth.Run(2, 5, "pc_K0")
        with depth.study_lock(self.out):
            folder = self.native(job, partial=True)
        for name, payload in (("config.json", b"{"), ("checkpoint.json", None),
                              ("checkpoint.json", b"{}"), ("status.json", b"\xff"),
                              ("status.json", None), ("checkpoints/checkpoint_last.pt", b"")):
            with self.subTest(name=name, payload=payload):
                path = folder / name
                original = path.read_bytes()
                if payload is None:
                    path.unlink()
                else:
                    path.write_bytes(payload)
                plan = self.plan((2,), (5,), resume=True)
                self.assertFalse(plan.blockers)
                self.assertIsNotNone(plan.before_run)
                self.assertIn(path.name, " ".join(plan.notes))
                path.write_bytes(original)
                with self.assertRaisesRegex(ValueError, "changed after planning"):
                    plan.before_run()
                self.assertTrue(path.exists())
        self.assertIsNone(self.plan((2,), (5,), resume=True).before_run)
        proof = folder / "checkpoint.json"
        with patch.object(records, "digest", side_effect=PermissionError("denied")):
            self.assertTrue(self.plan((2,), (5,), resume=True).blockers)
        depth.write_json(proof, dict(records.read_record(proof), script_sha256="b" * 64))
        self.assertTrue(self.plan((2,), (5,), resume=True).blockers)
        for name in ("result.json", divergence.RECORD):
            (folder / name).write_bytes(b"\0")
            plan = self.plan((2,), (5,), resume=True)
            self.assertTrue(plan.blockers)
            self.assertIsNone(plan.before_run)
            (folder / name).unlink()

    def test_recovery_handles_multiple_corrupt_peers_and_respects_the_selection(self):
        pc, astro, outside, _ = depth.grid((2, 4), (5,), depth.MODELS)
        with depth.study_lock(self.out):
            for job in (pc, astro, outside):
                depth.checkpoint(self.native(job, partial=True)).write_bytes(b"truncated")
        plan = self.plan((2,), (5,), resume=True)
        self.assertFalse(plan.blockers)
        self.assertEqual(len(plan.commands), 2)
        with redirect_stdout(StringIO()):
            plan.before_run()
        self.assertTrue(depth.checkpoint(outside.folder(self.out)).exists())
        for job in (pc, astro):
            self.assertFalse(job.folder(self.out).exists())
            saved, = self.out.glob(f"runs/{job.key}-interrupted-*")
            self.assertEqual(depth.checkpoint(saved).read_bytes(), b"truncated")

    def test_divergence_is_terminal_and_the_valid_pair_member_is_reported(self):
        job = depth.Run(2, 6, "pc_K0")
        with depth.study_lock(self.out):
            for other in depth.grid((2,), (5, 6), depth.MODELS):
                if other != job:
                    self.native(other)
            folder = self.diverged(job, 50, batch=938, phase="train_batch", metric="ce_before")
        before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
        for resume in (False, True):
            plan = self.plan((2,), (5, 6), resume=resume)
            self.assertFalse(plan.blockers or plan.commands)
            self.assertEqual(plan.tasks[job.key], "diverged")
        notes = "\n".join(plan.notes)
        self.assertIn("Run states: complete 3, diverged 1, interrupted 0, pending 0.", notes)
        self.assertIn(f"{job.key}: epoch 50, batch 938 of 938, train_batch, ce_before = nan; last valid epoch 49; "
                      "checkpoint of epoch 49 kept", notes)
        self.assertIn("without a complete pair: depth 2, seeds [6]", notes)
        repeat = self.plan((2,), (5, 6), repeat_diverged=True)
        self.assertEqual(len(repeat.commands), 1)
        self.assertEqual(repeat.commands[0][-1], "--repeat-diverged")
        self.assertEqual(list(repeat.isolated), [0])
        with self.assertRaisesRegex(ValueError, "without a new record"):
            repeat.isolated[0].record()  # the old record cannot vouch for a new exit code
        with redirect_stdout(StringIO()) as output:
            report = self.plan((2,), (5, 6), report=True)
            self.assertFalse(report.blockers)
            analysis.main(report.commands[0][2:])
        self.assertIn("excluded from epoch-50 estimates without imputation: 1.", output.getvalue())
        summary, = table(self.out / "summary.csv")
        self.assertEqual([summary[k] for k in ("planned_pairs", "n_pairs", "incomplete_pairs", "missing_seeds",
                                               "diverged_pc", "diverged_astro", "interrupted", "pending")],
                         ["2", "1", "1", "6", "1", "0", "0", "0"])
        self.assertAlmostEqual(float(summary["delta_frozen_test_acc_pp_mean"]), 6)
        self.assertEqual(summary["delta_frozen_test_acc_pp_sd"], "")
        runs = table(self.out / "runs.csv")
        self.assertEqual(sorted((r["seed"], r["model"]) for r in runs),
                         [("5", "full_astro_pc"), ("5", "pc_K0"), ("6", "full_astro_pc")])
        self.assertEqual(len(table(self.out / "pairs.csv")), 1)
        self.assertEqual(len(table(self.out / "curves.csv")), 150)
        outcome = {(r["seed"], r["model"]): r for r in table(self.out / "outcomes.csv")}
        self.assertEqual([outcome["6", "pc_K0"][k] for k in (
            "status", "epochs_completed", "divergence_epoch", "divergence_batch", "phase", "metric", "kind",
            "last_valid_epoch", "previous_divergences")],
            ["diverged", "49", "50", "938", "train_batch", "ce_before", "nan", "49", "0"])
        self.assertEqual(outcome["6", "full_astro_pc"]["status"], "complete")
        self.assertEqual(before, {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()})

    def test_report_without_complete_pairs_leaves_the_estimates_missing(self):
        pc4, astro4 = depth.Run(4, 5, "pc_K0"), depth.Run(4, 5, "full_astro_pc")
        pc6, astro6 = depth.Run(6, 5, "pc_K0"), depth.Run(6, 5, "full_astro_pc")
        with depth.study_lock(self.out):
            self.native(astro4)
            self.diverged(pc4, 1, batch=1, phase="train_batch", metric="ce_after", kind="+inf")
            self.diverged(astro6, 3, metric="test_acc", kind="-inf")
            self.native(pc6, partial=True)
        plan = self.plan((4, 6), (5,), resume=True)
        self.assertFalse(plan.blockers)
        command, = plan.commands
        self.assertEqual([command[command.index(flag) + 1] for flag in ("--depth", "--model")], ["6", "pc_K0"])
        self.assertIn("--resume", command)
        notes = "\n".join(plan.notes)
        self.assertIn("Run states: complete 1, diverged 2, interrupted 1, pending 0.", notes)
        self.assertIn("epoch 1, batch 1 of 938, train_batch, ce_after = +inf; last valid epoch 0; "
                      "no valid epoch or checkpoint", notes)
        self.assertIn("epoch 3, evaluation, test_acc = -inf; last valid epoch 2", notes)
        self.assertIn("without a complete pair: depth 4, seeds [5]; depth 6, seeds [5].", notes)
        with redirect_stdout(StringIO()):
            report = self.plan((4, 6), (5,), report=True)
            self.assertFalse(report.blockers)
            analysis.main(report.commands[0][2:])
        summary = table(self.out / "summary.csv")
        self.assertEqual([[row[k] for k in ("depth", "planned_pairs", "n_pairs", "missing_seeds", "diverged_pc",
                                            "diverged_astro", "interrupted", "pending")] for row in summary],
                         [["4", "1", "0", "5", "1", "0", "0", "0"], ["6", "1", "0", "5", "0", "1", "1", "0"]])
        self.assertFalse(any(row[f"{name}_{stat}"] for row in summary for name in analysis.PAIR_METRICS
                             for stat in ("mean", "sd")))
        self.assertEqual((self.out / "pairs.csv").read_text(encoding="utf-8").splitlines(),
                         [",".join(analysis.PAIR_FIELDS)])
        run, = table(self.out / "runs.csv")
        self.assertEqual((run["depth"], run["model"], run["epochs"]), ("4", "full_astro_pc", "50"))
        self.assertEqual([r["status"] for r in table(self.out / "outcomes.csv")],
                         ["diverged", "complete", "interrupted", "diverged"])

    def test_inconsistent_divergence_records_block_plans_and_reports(self):
        job = depth.Run(2, 6, "pc_K0")
        with depth.study_lock(self.out):
            folder = self.diverged(job, 3, batch=2, phase="train_batch", metric="ce_after", kind="-inf")
        path, status = folder / divergence.RECORD, folder / "status.json"
        original, state = records.read_record(path), records.read_record(status)
        self.assertFalse(self.plan((2,), (6,)).blockers)
        changes = (
            dict(observed=dict(ce_after=0.5)), dict(kind="nan"), dict(last_valid_epoch=1), dict(batch=939),
            dict(batch=None), dict(phase="evaluation"), dict(checkpoint=dict(epochs=2, sha256="0" * 64)),
            dict(checkpoint=None), dict(metrics_sha256=depth.fingerprint([])), dict(orders=original["orders"][:2]),
            dict(seed=7), dict(status="failed"), dict(init_sha256="b" * 64),
        )
        for change in changes:
            with self.subTest(change=change):
                depth.write_json(path, dict(original, **change))
                self.assertTrue(self.plan((2,), (6,), resume=True).blockers)
                self.assertTrue(self.plan((2,), (6,), report=True).blockers)
        # Python accepts NaN tokens; the record must still be strict JSON.
        path.write_text(json.dumps(dict(original, diagnostics=dict(delta_ce=float("nan")))), encoding="utf-8")
        self.assertTrue(self.plan((2,), (6,)).blockers)
        depth.write_json(path, original)
        for change in (dict(status="running"), dict(last_completed_epoch=3), dict(status="completed")):
            with self.subTest(change=change):
                depth.write_json(status, dict(state, **change))
                self.assertTrue(self.plan((2,), (6,)).blockers)
        # Between the record and the status, the vendor status is still "failed".
        depth.write_json(status, dict(state, status="failed"))
        self.assertFalse(self.plan((2,), (6,)).blockers)
        depth.checkpoint(folder).write_bytes(b"divergent weights")
        self.assertTrue(self.plan((2,), (6,)).blockers)

    def test_trainer_reports_a_divergence_without_retraining(self):
        job = depth.Run(8, 5, "pc_K0")
        with depth.study_lock(self.out):
            folder = self.diverged(job, 50, phase="train_epoch", metric="epoch_mean_dW_rms", kind="+inf")
        record = records.read_record(folder / divergence.RECORD)
        before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
        argv = ["depth_mnist", "--out", str(self.out), "--depth", "8", "--seed", "5", "--model", "pc_K0"]
        with patch.object(trainer, "runtime", side_effect=AssertionError("retrained")), \
                redirect_stdout(StringIO()) as output:
            for resume in (False, True):
                self.assertEqual(trainer.run(job, options(out=self.out, resume=resume)), record)
            with patch.object(sys, "argv", [*argv, "--resume"]), self.assertRaises(SystemExit) as stop:
                trainer.main()
            self.assertEqual(stop.exception.code, divergence.EXIT_CODE)
            with self.assertRaisesRegex(AssertionError, "retrained"):
                trainer.run(job, options(out=self.out, repeat_diverged=True))
        self.assertIn("not retrained without --repeat-diverged", output.getvalue())
        self.assertEqual(before, {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()})

    def test_queue_continues_after_a_recorded_divergence_and_stops_on_other_failures(self):
        with depth.study_lock(self.out):
            for job in depth.grid((2,), (5,), depth.MODELS):
                self.native(job)
        pc, astro = depth.Run(2, 6, "pc_K0"), depth.Run(2, 6, "full_astro_pc")

        def queue_run(outcomes):
            calls = []

            def process(command, **kwargs):
                job = depth.Run(int(command[command.index("--depth") + 1]), int(command[command.index("--seed") + 1]),
                                command[command.index("--model") + 1])
                calls.append(job)
                return subprocess.CompletedProcess(command, outcomes[job]())

            with patch.object(subprocess, "run", side_effect=process), redirect_stdout(StringIO()) as output, \
                    redirect_stderr(output):
                try:
                    code = cli.main(["run", "depth", "--depths", "2", "--seeds", "5,6", "--output", str(self.out)])
                except SystemExit as exc:
                    code = exc.code
            return code, calls, output.getvalue()

        def diverge():
            self.diverged(pc, 2, metric="test_loss")
            return divergence.EXIT_CODE

        def complete():
            self.native(astro)
            return 0

        code, calls, text = queue_run({pc: diverge, astro: complete})
        self.assertEqual((code, calls), (divergence.EXIT_CODE, [pc, astro]))
        self.assertIn("Summary of numerical divergences: 1.", text)
        self.assertIn("Blocked: paired contrast at depth 2, seed 6", text)
        self.assertFalse(self.plan((2,), (5, 6), resume=True).commands)
        for job in (pc, astro):
            shutil.rmtree(job.folder(self.out))
        code, calls, text = queue_run({pc: lambda: 1, astro: complete})
        self.assertEqual((code, calls), (1, [pc]))
        self.assertNotIn("Summary", text)
        code, calls, text = queue_run({pc: lambda: divergence.EXIT_CODE, astro: complete})
        self.assertEqual((code, calls), (2, [pc]))
        self.assertIn("without a valid divergence record", text)


class DivergenceTests(unittest.TestCase):
    class Tensor:
        """Stands for a device tensor: any conversion would be a device read."""

        def __float__(self):
            raise AssertionError("device read")

        item = tolist = __float__

    def test_only_cpu_numbers_and_the_first_non_finite_value(self):
        divergence.check("train_batch", 1, 1, ce_before=2.3, ce_after=2)
        for value, kind in ((float("nan"), "nan"), (float("inf"), "+inf"), (float("-inf"), "-inf")):
            with self.assertRaises(divergence.Divergence) as caught:
                divergence.check("evaluation", 7, None, test_loss=0.1, test_acc=value, other=float("nan"))
            failure = caught.exception
            self.assertEqual((failure.phase, failure.metric, failure.kind, failure.epoch, failure.batch),
                             ("evaluation", "test_acc", kind, 7, None))
            self.assertEqual(failure.observed, dict(test_loss=0.1, test_acc=kind, other="nan"))
            self.assertNotIsInstance(failure, (ValueError, RuntimeError, ArithmeticError))
        for value in (True, None, "nan", self.Tensor()):
            with self.assertRaises(TypeError):
                divergence.check("train_epoch", 1, train_loss=value)
        self.assertEqual(divergence.encode(dict(x=self.Tensor(), y=(float("-inf"), 1.5), z={1: None})),
                         dict(x="<Tensor>", y=["-inf", 1.5], z={"1": None}))

    def test_monitor_diagnoses_only_after_an_essential_metric_fails(self):
        store = [dict(epoch=1, step=1, ce_before=2.0, ce_after=1.5), dict(epoch=2, step=1, ce_before=1.4, ce_after=1.2)]
        monitor, model = trainer.Monitor(["a" * 64, "b" * 64]), object()
        optional = dict(pc_cos_G_M_layers=[float("nan")], weights=self.Tensor())
        with patch.object(divergence, "nonfinite", side_effect=AssertionError("diagnostics before a failure")):
            monitor.start(2, model, store)
            monitor.batch = 1
            monitor.check("train_batch", optional, ce_before=1.0, ce_after=0.9)  # undefined optional diagnostics
            monitor.check("train_epoch", train_loss=1.0, train_acc=0.5)
        with patch.object(divergence, "nonfinite", return_value={"layers.0.weight": dict(nan=3, size=12)}) as scan, \
                self.assertRaises(divergence.Divergence) as caught:
            monitor.check("train_epoch", epoch_mean_dW_rms=float("inf"))
        scan.assert_called_once_with(model)
        failure = caught.exception
        self.assertEqual((failure.phase, failure.metric, failure.kind, failure.epoch, failure.batch),
                         ("train_epoch", "epoch_mean_dW_rms", "+inf", 2, None))
        self.assertEqual(failure.observed, dict(train_loss=1.0, train_acc=0.5, epoch_mean_dW_rms="+inf"))
        self.assertEqual(failure.diagnostics["epoch_trace"], [[1, 1.4, 1.2]])
        self.assertEqual(failure.diagnostics["nonfinite_tensors"], {"layers.0.weight": dict(nan=3, size=12)})
        monitor.batch = 2
        with patch.object(divergence, "nonfinite", return_value={}), \
                self.assertRaises(divergence.Divergence) as caught:
            monitor.check("train_batch", optional, ce_before=float("nan"), ce_after=0.5)
        failure = caught.exception
        self.assertEqual((failure.batch, failure.observed), (2, dict(ce_before="nan", ce_after=0.5)))
        self.assertEqual(failure.diagnostics["batch_metrics"], dict(pc_cos_G_M_layers=["nan"], weights="<Tensor>"))
        json.dumps(failure.diagnostics, allow_nan=False)
        self.assertEqual(divergence.describe(dict(epoch=2, batch=2, batches=938, phase="train_batch",
                                                  metric="ce_before", kind="nan", last_valid_epoch=1)),
                         "epoch 2, batch 2 of 938, train_batch, ce_before = nan; last valid epoch 1; "
                         "checkpoint of epoch 1 kept")


@unittest.skipUnless(find_spec("torch"), "CPU replay requires PyTorch")
class CpuReplayTests(StudyCase):
    def _check_split_rounding(self, job):
        """Check native two-round FP32 draws and the published one-round values independently."""
        import torch

        rng = torch.Generator().manual_seed(job.seed)
        native, canonical = sha256(), sha256()
        dims = (784, *job.hidden, 10)
        for inputs, outputs in zip(dims, dims[1:]):
            bound = 1 / math.sqrt(inputs)
            for shape in ((outputs, inputs), (outputs,)):
                u = torch.rand(shape, generator=rng, dtype=torch.float32)
                native.update((u * (2 * bound) - bound).numpy().tobytes())
                canonical.update(((2 * u - 1) * bound).numpy().tobytes())
        self.assertEqual(canonical.hexdigest(), depth.REFERENCE[job.seed][0])
        self.assertNotEqual(native.digest(), canonical.digest())

        # Observe the real validation call. Production must still refuse a
        # non-reference initialization, even if only its rounding differs.
        with patch.object(depth, "check_trajectory", wraps=depth.check_trajectory) as check:
            with self.assertRaisesRegex(ValueError, "initialization differs from static50"):
                trainer.replay(job)
        check.assert_called_once()
        actual, initial, orders = check.call_args.args
        self.assertEqual(actual, job)
        self.assertEqual(initial, native.hexdigest())
        self.assertEqual(check.call_args.kwargs, {"complete": True})
        depth.check_trajectory(job, canonical.hexdigest(), orders, complete=True)
        return orders

    def test_all_reference_orders_and_initializations_without_training(self):
        import torch

        before = torch.get_rng_state()
        self.assertEqual(set(depth.REFERENCE), set(range(25)))
        # Some Windows CPU builds round the multiply before the addition in
        # uniform_(). Probe the kernel without advancing the global RNG.
        bound = 1 / math.sqrt(784)
        u = torch.rand(64, generator=torch.Generator().manual_seed(0))
        probe = torch.empty_like(u).uniform_(-bound, bound, generator=torch.Generator().manual_seed(0))
        split = torch.equal(probe, u * (2 * bound) - bound)
        if not split:
            self.assertTrue(torch.equal(probe, (2 * u - 1) * bound))
        for seed in depth.SEEDS:
            job = depth.Run(4, seed, "pc_K0")
            if split:
                orders = self._check_split_rounding(job)
            else:
                result = trainer.replay(job)
                self.assertEqual(result.initial, depth.REFERENCE[seed][0])
                orders = result.orders
            self.assertEqual(len(orders), 50)
            self.assertEqual(sha256("".join(orders).encode()).hexdigest(), depth.REFERENCE[seed][1])
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    @unittest.skipUnless(all(find_spec(p) for p in ("torchvision", "pandas", "sklearn", "matplotlib")),
                         "Vendor loop dependencies unavailable")
    def test_interrupted_vendor_loop_restores_sampler_and_masks_with_mocked_steps(self):
        import torch
        from torch.utils.data import DataLoader

        job = depth.Run(2, 12, "full_astro_pc")
        args = options(out=self.out, device="cpu", workers=0, original=True, resume=True)
        seen = []

        def make_loaders(cfg, device):
            return DataLoader(range(65), batch_size=64, shuffle=True), DataLoader(range(7), batch_size=64)

        def fake_epoch(**kwargs):
            self.assertIsNone(kwargs["diagnostics_csv_path"])
            mask = kwargs["model"].phago[0].alive_mask
            if kwargs["epoch"] == 1:
                mask[0, 0] = False
            else:
                self.assertFalse(mask[0, 0].item())
            batches = list(kwargs["loader"])
            seen.append([i for batch in batches for i in batch.tolist()])
            if len(seen) == 2:
                raise KeyboardInterrupt
            for step in range(1, len(batches) + 1):
                kwargs["metrics_store"].append(dict(epoch=kwargs["epoch"], step=step, dW_rms_layers_mean=0.1))
                kwargs["state"].total_neural_actions += 50
            return 0.3, 0.8, kwargs["state"]

        def fake_evaluate(model, loader, device):
            self.assertEqual(len(next(iter(loader))), 7)
            return 0.2, 0.9

        def short_metrics(folder, seed):
            return queue.checked_csv(folder / "metrics.csv", seed, ("epoch",), {("1",), ("2",), ("3",)},
                                     ("train_loss", "test_loss", "train_acc", "test_acc"))

        with patch.multiple(depth, EPOCHS=3, TRAIN_SIZE=65, TEST_SIZE=7, BATCHES=2, REFERENCE={}), \
                patch.object(queue, "static_epochs", short_metrics), patch.object(sys, "path", sys.path.copy()), \
                patch.object(torch.cuda, "is_available", return_value=False), patch.dict(os.environ), \
                patch.object(trainer, "prepare_mnist") as prepare, redirect_stdout(StringIO()):
            runtime = trainer.runtime(job, args)
            with depth.study_lock(self.out):
                job.folder(self.out).mkdir(parents=True)
                (job.folder(self.out) / "keep").write_bytes(b"original data")
            with patch.object(trainer, "runtime", return_value=runtime), patch.multiple(
                    runtime[0], make_data_loaders=make_loaders, train_one_epoch_pc=fake_epoch, evaluate=fake_evaluate):
                with self.assertRaises(KeyboardInterrupt):
                    trainer.run(job, args)
                proof = depth.read_checkpoint(job.folder(self.out), job)
                self.assertEqual(proof["epochs"], 1)
                path = job.folder(self.out) / "checkpoint.json"
                depth.write_json(path, dict(proof, orders=["a" * 64], order_sha256="a" * 64))
                with self.assertRaisesRegex(ValueError, "checkpoint prefix"):
                    trainer.run(job, args)
                depth.write_json(path, proof)
                trainer.run(job, args)
            curve = depth.read_curve(job.folder(self.out), job)
            self.assertEqual(prepare.call_count, 2)
        self.assertEqual(seen[1], seen[2])
        digest = sha256()
        for indices, recorded in zip((seen[0], seen[2], seen[3]), curve.proof["orders"], strict=True):
            digest.update(array("I", indices))
            self.assertEqual(digest.hexdigest(), recorded)
        preserved, = self.out.rglob("keep")
        self.assertEqual(preserved.read_bytes(), b"original data")


@contextmanager
def vendor_modules():
    """Import the flat 2db791e modules afresh, as each trainer process does, and forget them afterwards."""
    from reproduction.experiments import worker

    folders = {worker.VENDOR, worker.TRAINING, worker.HERE}

    def flat():
        return [name for name, module in sys.modules.items() if "." not in name
                and getattr(module, "__file__", None) and Path(module.__file__).parent in folders]

    saved = {name: sys.modules.pop(name) for name in flat()}
    try:
        with patch.object(sys, "path", sys.path.copy()):
            yield
    finally:
        for name in flat():
            del sys.modules[name]
        sys.modules.update(saved)


@contextmanager
def tensor_reads(counts: Counter):
    """Count every copy of tensor values into Python: on CUDA each one would synchronize."""
    import torch

    with ExitStack() as stack:
        for name in ("item", "tolist", "numpy", "cpu", "__float__", "__int__", "__index__", "__bool__"):
            def counted(self, *args, _name=name, _read=getattr(torch.Tensor, name), **kwargs):
                counts[_name] += 1
                return _read(self, *args, **kwargs)
            stack.enter_context(patch.object(torch.Tensor, name, counted))
        yield counts


def plain(value):
    """Checkpoint content, comparable across separately imported vendor modules."""
    if is_dataclass(value) and not isinstance(value, type):
        return dict(type=type(value).__name__, fields=plain(vars(value)))
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, deque)):
        return [plain(item) for item in value]
    return value


def snapshot(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


@unittest.skipUnless(all(find_spec(p) for p in ("torch", "torchvision", "pandas", "sklearn", "matplotlib")),
                     "Vendor loop dependencies unavailable")
class VendorDivergenceTests(StudyCase):
    """The real 2db791e epochs, original and optimized, for three short epochs of MNIST-shaped noise."""

    def setUp(self):
        super().setUp()
        import torch

        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.multiple(depth, EPOCHS=3, TRAIN_SIZE=65, TEST_SIZE=7, BATCHES=2))
        stack.enter_context(patch.object(queue, "static_epochs", lambda folder, seed: queue.checked_csv(
            folder / "metrics.csv", seed, ("epoch",), {("1",), ("2",), ("3",)},
            ("train_loss", "test_loss", "train_acc", "test_acc", "epoch_mean_dW_rms"))))
        stack.enter_context(patch.object(torch.cuda, "is_available", return_value=False))
        stack.enter_context(patch.dict(os.environ))
        stack.enter_context(patch.object(trainer, "prepare_mnist"))
        stack.enter_context(patch.object(validation, "receipt_for",
                                         lambda fp: dict(fingerprint=fp, level="standard", passed=True)))
        stack.enter_context(patch.object(validation, "_complete_report", return_value=True))
        with patch.object(depth, "check_trajectory"):
            canonical = trainer.replay(depth.Run(4, 5, "pc_K0"))
        stack.enter_context(patch.dict(depth.REFERENCE, {5: (
            canonical.initial, sha256("".join(canonical.orders).encode()).hexdigest())}))
        generator = torch.Generator().manual_seed(0)
        self.data = [(torch.rand(n, 1, 28, 28, generator=generator), torch.randint(0, 10, (n,), generator=generator))
                     for n in (depth.TRAIN_SIZE, depth.TEST_SIZE)]

    def train(self, out, job, engine, fault=None, *, guard=True, reads=None, **flags):
        """One trainer process. A fault (phase, epoch, batch, metric, value) replaces a scalar the vendor
        has already read, as a diverging update would; an exception value is raised instead."""
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from reproduction.experiments import worker

        phase, number, index, metric, value = fault or (None,) * 5
        args = options(out=out, device="cpu", workers=0, original=engine == "original", plan=False, **flags)
        self.saves = []
        with vendor_modules(), ExitStack() as stack:
            stack.enter_context(redirect_stdout(StringIO()))
            runtime = trainer.runtime(job, args)
            self.assertEqual(runtime[3], engine)
            train, module = runtime[0], sys.modules["engine"]
            step, test, mean_dw, save = (module.pc_train_batch, train.evaluate, train.compute_epoch_mean_dw,
                                         train.save_training_checkpoint)
            batches, evaluations = [], []

            def loaders(cfg, device):
                kind = worker.CachedLoader if engine == "optimized" else DataLoader
                pair = [kind(TensorDataset(*data), batch_size=depth.BATCH_SIZE, shuffle=shuffle)
                        for data, shuffle in zip(self.data, (True, False))]
                if engine == "optimized":
                    with torch.random.fork_rng(devices=[]):  # fill the caches, as with torchvision MNIST
                        for loader in pair:
                            for _ in loader:
                                pass
                return pair

            def batch(**kwargs):
                batches.append(None)
                hit = phase == "train_batch" and divmod(len(batches) - 1, depth.BATCHES) == (number - 1, index - 1)
                if hit and isinstance(value, BaseException):
                    raise value
                loss, correct, metrics, state = step(**kwargs)
                if hit:
                    metrics = dict(metrics, **{metric: value})
                    loss = value if metric == "ce_before" else loss
                return loss, correct, metrics, state

            batch.checked = getattr(step, "checked", None)

            def evaluate(model, loader, device):
                evaluations.append(None)
                loss, accuracy = test(model, loader, device)
                if (phase, len(evaluations)) == ("evaluation", number):
                    return (value, accuracy) if metric == "test_loss" else (loss, value)
                return loss, accuracy

            def mean(method_metrics, epoch):
                result = mean_dw(method_metrics, epoch)
                return value if (phase, epoch) == ("train_epoch", number) else result

            def saving(run_dir, **kwargs):
                path = save(run_dir, **kwargs)
                state = torch.load(path, map_location="cpu", weights_only=False)
                del state["elapsed_time_seconds"], state["saved_at"]
                self.saves.append((kwargs["epoch"], records.digest(path), plain(state)))
                return path

            stack.enter_context(patch.multiple(train, make_data_loaders=loaders, evaluate=evaluate,
                                               compute_epoch_mean_dw=mean, save_training_checkpoint=saving))
            stack.enter_context(patch.object(module, "pc_train_batch", batch))
            stack.enter_context(patch.object(trainer, "runtime", return_value=runtime))
            if not guard:
                stack.enter_context(patch.object(trainer.Monitor, "check", lambda *args, **kwargs: None))
            if reads is not None:
                stack.enter_context(tensor_reads(reads))
            return trainer.run(job, args)

    def check_divergence(self, out, job, record, fault, reference=None):
        """Re-read from disk: the record, the valid prefix and the last checkpoint written before the failure."""
        from reproduction.experiments.optimized_pc import check_bits

        phase, epoch, batch, metric, value = fault
        folder, last = job.folder(out), epoch - 1
        text = (folder / divergence.RECORD).read_text(encoding="utf-8")
        self.assertEqual(json.loads(text, parse_constant=self.fail), record)
        self.assertEqual(depth.read_divergence(folder, job).proof, record)
        self.assertEqual({k: record[k] for k in ("status", "model", "seed", "depth", "hidden", "epoch", "batch",
                                                 "phase", "metric", "kind", "last_valid_epoch")},
                         dict(status=divergence.STATUS, model=job.model, seed=job.seed, depth=job.depth,
                              hidden=list(job.hidden), epoch=epoch, batch=batch, phase=phase, metric=metric,
                              kind=divergence.kind(value), last_valid_epoch=last))
        self.assertEqual(record["observed"][metric], divergence.kind(value))
        diagnostics = record["diagnostics"]
        self.assertEqual(diagnostics["nonfinite_tensors"], {})  # the injected value never reached the weights
        self.assertEqual([row[0] for row in diagnostics["epoch_trace"]],
                         list(range(1, (batch or depth.BATCHES + 1))))
        if batch:
            self.assertEqual(diagnostics["batch_metrics"][metric], divergence.kind(value))
        self.assertFalse((folder / "result.json").exists())
        status = depth.read_status(folder, job)
        self.assertEqual((status["status"], status["last_completed_epoch"]), (divergence.STATUS, last))
        self.assertEqual([saved for saved, *_ in self.saves], list(range(1, epoch)))  # none after the failure
        rows = depth.read_metrics(folder, job, last)
        self.assertEqual(len(rows), last)
        if last:
            self.assertEqual(record["checkpoint"], dict(epochs=last, sha256=self.saves[-1][1]))
            self.assertEqual(records.digest(depth.checkpoint(folder)), self.saves[-1][1])
        else:
            self.assertIsNone(record["checkpoint"])
            self.assertFalse(depth.checkpoint(folder).exists() or (folder / "metrics.csv").exists())
        if reference:
            source, saves = reference
            self.assertEqual(rows, depth.read_metrics(job.folder(source), job)[:last])
            for (_, _, kept), (_, _, expected) in zip(self.saves, saves[:last], strict=True):
                check_bits(kept, expected, "checkpoint")

    def test_finite_runs_are_identical_with_or_without_the_guard_and_read_no_more_values(self):
        from reproduction.experiments.optimized_pc import check_bits

        for engine, job in (("original", depth.Run(8, 5, "pc_K0")), ("optimized", depth.Run(6, 5, "full_astro_pc"))):
            with self.subTest(engine=engine):
                runs = []
                for guard in (True, False):
                    out, reads = self.base / f"{engine}-{guard}", Counter()
                    self.assertIsNone(self.train(out, job, engine, guard=guard, reads=reads))
                    folder = job.folder(out)
                    runs.append((reads, self.saves, (folder / "metrics.csv").read_bytes(),
                                 depth.read_curve(folder, job).proof["orders"]))
                (reads, saves, metrics, orders), (other, unguarded, *rest) = runs
                self.assertGreater(reads["item"], 0)
                self.assertEqual(reads, other)
                self.assertEqual([metrics, orders], rest)
                self.assertEqual([epoch for epoch, *_ in saves], [1, 2, 3, 3])
                for (_, _, left), (_, _, right) in zip(saves, unguarded, strict=True):
                    check_bits(left, right, "checkpoint")

    def test_last_epoch_divergence_keeps_the_valid_prefix_and_repeats_only_explicitly(self):
        """The regression: finite epochs, then a non-finite metric in the last one (epoch 50 of the study)."""
        from reproduction.experiments.optimized_pc import check_bits

        job, fault = depth.Run(8, 5, "pc_K0"), ("train_epoch", 3, None, "epoch_mean_dW_rms", math.inf)
        reference = self.base / "reference"
        self.assertIsNone(self.train(reference, job, "original"))
        expected = self.saves
        record = self.train(self.out, job, "original", fault)
        self.check_divergence(self.out, job, record, fault, (reference, expected))
        self.assertEqual(divergence.describe(record), "epoch 3, train_epoch, epoch_mean_dW_rms = +inf; "
                                                      "last valid epoch 2; checkpoint of epoch 2 kept")
        folder = job.folder(self.out)
        before = snapshot(folder)
        with patch.object(trainer, "runtime", side_effect=AssertionError("retrained")), redirect_stdout(StringIO()):
            self.assertEqual(trainer.run(job, options(out=self.out, resume=True, plan=False)), record)
        plan = Plan(REGISTRY["depth"], self.out, (5,), ("pc_K0",))
        depth.configure(plan, options(resume=True), (8,))
        self.assertEqual((plan.commands, plan.blockers), ([], []))
        self.assertEqual(snapshot(folder), before)
        self.assertIsNone(self.train(self.out, job, "original", repeat_diverged=True))
        history, = self.out.glob(f"runs/{job.key}-diverged-*")
        self.assertEqual(snapshot(history), before)
        self.assertEqual((folder / "metrics.csv").read_bytes(), (job.folder(reference) / "metrics.csv").read_bytes())
        for (_, _, repeated), (_, _, original) in zip(self.saves, expected, strict=True):
            check_bits(repeated, original, "checkpoint")

    def test_divergence_in_the_first_or_last_batch_or_in_evaluation_stops_only_that_run(self):
        cases = (("original", depth.Run(2, 5, "full_astro_pc"), ("train_batch", 1, 1, "ce_before", math.nan)),
                 ("optimized", depth.Run(6, 5, "full_astro_pc"), ("train_batch", 2, 2, "ce_after", -math.inf)),
                 ("optimized", depth.Run(4, 5, "pc_K0"), ("evaluation", 2, None, "test_loss", math.nan)))
        for engine, job, fault in cases:
            with self.subTest(engine=engine, job=job.key, phase=fault[0]):
                reference = None
                if fault[1] > 1:
                    source = self.base / f"reference-{job.key}"
                    self.assertIsNone(self.train(source, job, engine))
                    reference = source, self.saves
                out = self.base / f"{engine}-{job.key}"
                self.check_divergence(out, job, self.train(out, job, engine, fault), fault, reference)

    def test_damaged_checkpoint_restarts_at_epoch_one_with_identical_trajectory(self):
        from reproduction.experiments.optimized_pc import check_bits

        job = depth.Run(2, 5, "full_astro_pc")
        with self.assertRaises(KeyboardInterrupt):
            self.train(self.out, job, "optimized", ("train_batch", 2, 1, None, KeyboardInterrupt()))
        folder = job.folder(self.out)
        first = self.saves[0][2]
        depth.checkpoint(folder).write_bytes(b"truncated")
        self.assertIsNone(self.train(self.out, job, "optimized", resume=True))
        self.assertEqual([epoch for epoch, *_ in self.saves], [1, 2, 3, 3])
        check_bits(first, self.saves[0][2], "checkpoint")
        saved, = self.out.glob(f"runs/{job.key}-interrupted-*")
        self.assertEqual(depth.checkpoint(saved).read_bytes(), b"truncated")
        self.assertEqual(depth.read_curve(folder, job).proof["epochs"], 3)

    def test_other_errors_propagate_and_leave_a_resumable_run(self):
        job = depth.Run(4, 5, "full_astro_pc")
        crash = RuntimeError("CUDA error: an illegal memory access was encountered")
        with self.assertRaises(RuntimeError) as caught:
            self.train(self.out, job, "optimized", ("train_batch", 2, 1, None, crash))
        self.assertIs(caught.exception, crash)
        folder = job.folder(self.out)
        self.assertFalse((folder / divergence.RECORD).exists())
        status = depth.read_status(folder, job)
        self.assertEqual((status["status"], status["last_completed_epoch"]), ("failed", 1))
        self.assertEqual([epoch for epoch, *_ in self.saves], [1])
        selection = depth.inspect(self.out, (job,), options(resume=True))
        self.assertEqual((list(selection.resumes), selection.diverged), ([job], {}))
        self.assertIsNone(self.train(self.out, job, "optimized", resume=True))
        self.assertEqual(depth.read_curve(folder, job).proof["epochs"], 3)


if __name__ == "__main__":
    unittest.main()
