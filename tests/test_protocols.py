"""Regression checks for the current root configuration and the local queue."""

from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from panel_fixtures import bundle as synthetic_bundle

from reproduction.experiments import run_experiments as queue
from reproduction.experiments.switch_protocol import TEST_NOISE_RULE, check_noise_output
from reproduction.experiments.testing.statistics.import_upstream import context_endpoints
from astropc.experiments import reference_config
from astropc.registry import VENDOR


ABLATIONS = ("pc_memory_K2", "astro_gain_only", "astro_gain_state_coupling",
             "astro_gain_state_coupling_leakage")


class ProtocolTests(unittest.TestCase):
    def test_mnist_variant_ladder(self):
        for stage in ("static50", "switch60000"):
            for level, name in enumerate(("pc_K0", *ABLATIONS, "passive_astro_pc", "full_astro_pc")):
                with self.subTest(stage=stage, model=name):
                    cfg = reference_config(name, stage)
                    self.assertEqual(cfg["pc_frac_memory_len"], 2 if level else 0)
                    self.assertEqual(cfg["astro_controller_enabled"], level >= 2)
                    self.assertEqual(cfg["astro_controller_state_coupling_enabled"], level >= 3)
                    self.assertEqual(cfg["astro_controller_leak_enabled"], level >= 4)
                    self.assertEqual(cfg["phago_enabled"], level >= 5)
                    self.assertEqual(cfg["astro_controller_dynamics"],
                                     "passive_slow_gain" if level == 5 else "astro_state")

    def test_package_dataset_dimensions(self):
        from astropc.core.config import Config
        for dataset, dims in (("xor", (2, 2)), ("mnist", (784, 10))):
            cfg = Config(dataset=dataset, device="cpu")
            cfg.validate()
            self.assertEqual(cfg.model_dims(), dims)
        with self.assertRaisesRegex(ValueError, "Unknown dataset"):
            Config(dataset="unknown").validate()

    def test_switching_rejects_incompatible_coupling(self):
        with TemporaryDirectory() as tmp, synthetic_bundle() as bundle:
            for stage in ("switch512", "switch60000"):
                attempt = Path(tmp) / stage
                with ZipFile(BytesIO(bundle.read(f"queue/{stage}-seed05.zip"))) as archive:
                    archive.extractall(attempt)
                queue.results(stage, 5, attempt)
                name = "protocol.json" if stage == "switch512" else "context_manifest.json"
                path = attempt / "data" / name
                manifest = json.loads(path.read_text())
                if stage == "switch512":
                    manifest["coupling"] = 0.75
                else:
                    del manifest["context_info"]["gaussian_noise"]["test_noise_seed"]
                    path.write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(ValueError, "Gaussian test noise"):
                        queue.results(stage, 5, attempt)
                    manifest["context_info"]["gaussian_noise"]["test_noise_seed"] = TEST_NOISE_RULE
                    manifest["variants"][1]["overrides"]["astro_controller_state_coupling_strength"] = .75
                path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "coupling"):
                    queue.results(stage, 5, attempt)

    def test_switching_refuses_old_noise_before_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            check_noise_output(root)
            (root / "pc_K0").mkdir()
            (root / "pc_K0/config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Missing"):
                check_noise_output(root)
            path = root / "context_manifest.json"
            gaussian = {}
            manifest = dict(contexts=["gaussian_noise"], context_info=dict(gaussian_noise=gaussian))
            for rule in (None, "35000 + seed + position"):
                if rule:
                    gaussian["test_noise_seed"] = rule
                path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "Gaussian test noise"):
                    check_noise_output(root)
            gaussian["test_noise_seed"] = TEST_NOISE_RULE
            path.write_text(json.dumps(manifest))
            check_noise_output(root)

    def test_optimized_worker_in_isolated_process(self):
        worker = Path(__file__).resolve().with_name("optimized_worker.py")
        subprocess.run([sys.executable, "-B", str(worker)], cwd=VENDOR, check=True)

    def test_resolved_reference_variants_and_fgsm_grids(self):
        probe = """
from dataclasses import asdict
import json
from config import Config
from exp_static_corruptions import make_variant_config
import sys
import exp_context_switching as stage_module
sys.path.insert(0,sys.argv[1])
from switch_protocol import install
install(stage_module)
from exp_context_switching import make_cfg, variant_specs
base = Config(device="cpu")
for spec in variant_specs(base):
    for stage, cfg in (("static50", make_variant_config(base, 5, spec["name"])),
                       ("switch60000", make_cfg(base, seed=5, **spec["overrides"]))):
        cfg.validate()
        pc = cfg.make_method_cfg()
        print(json.dumps([stage, spec["name"], asdict(cfg), cfg.get_hidden_dims(),
                          asdict(pc), getattr(pc, "log_drift_drives", False)], default=str))
"""
        rows = subprocess.check_output([sys.executable, "-B", "-c", probe, str(queue.EXPERIMENTS_DIR)], cwd=VENDOR, text=True)
        seen = set()
        for line in rows.splitlines():
            stage, name, cfg, hidden, pc, drift = json.loads(line)
            seen.add((stage, name))
            expected = reference_config(name, stage)
            self.assertEqual({k: cfg[k] for k in expected}, expected)
            self.assertEqual(hidden, [256, 256, 256, 128])
            self.assertFalse(drift)
            self.assertEqual(pc["frac_memory_len"], 0 if name == "pc_K0" else 2)
            self.assertEqual([pc[k] for k in ("infer_steps", "state_lr", "beta", "lr_weights", "frac_rho")],
                             [50, 0.025, 3.0, 0.075, 0.85])
            ctrl = pc["astro_controller"]
            self.assertEqual(ctrl["update_period_steps"], 100)
            if ctrl["state_coupling_enabled"]:
                self.assertEqual(ctrl["state_coupling_strength"], 0.5)
        self.assertEqual(seen, {(s, m) for m in (*queue.THREE, *ABLATIONS) for s in ("static50", "switch60000")})
        command = queue.command("fgsm50", 5, Path("."), Path("."), Path("."))
        epsilons = command[command.index("--epsilons") + 1]
        self.assertEqual(list(map(float, epsilons.split(","))), [0, .01, .02, .03, .04, .05])

    def test_small_panel_uses_paired_updates_and_all_test_contexts(self):
        # Exercise the actual variant builder and loop without building or training a network.
        probe = """
import sys
import torch
import exp_context_switching as stage
import pc
sys.path.insert(0, sys.argv[1])
from extend_context_512 import train_seed
from switch_protocol import install, small_protocol
install(stage)
protocol = small_protocol()
assert protocol["coupling"] == 0.5
contexts = protocol["schedule"][:5]
assert protocol["schedule"] == contexts * 3 and protocol["epochs_per_block"] == 2
models = ("pc_K0", "full_astro_pc", "passive_astro_pc")
batches, coupling = [], []
def build(cfg, device, context_dim):
    assert context_dim == 5
    batches.append([])
    if cfg.astro_controller_state_coupling_enabled:
        coupling.append(cfg.astro_controller_state_coupling_strength)
    return torch.nn.Identity()
def update(model, x, y, config, state):
    batches[-1].append(x[:, 0].tolist())
    return None, None, None, state
stage.build_context_model = build
pc.initialize_pc_train_state = lambda model, config: None
pc.pc_train_batch = update
train = (torch.arange(512).reshape(-1, 1), torch.zeros(512, dtype=torch.long))
test = (torch.eye(10), torch.arange(10))
cache = {part: dict.fromkeys(contexts, data) for part, data in [("train", train), ("test", test)]}
rows = train_seed(7, models, protocol, cache)
assert coupling and set(coupling) == {0.5}
assert len(batches) == 3 and batches[0] == batches[1] == batches[2]
assert len(batches[0]) == 15 * protocol["updates_per_block"] == 240
assert len(rows) == 225 and all(r["test_acc"] == 1 for r in rows)
assert [(r["model_name"], r["block_index"], r["trained_context"], r["eval_context"]) for r in rows] == [
    (model, block, ctx, ev) for model in models for block, ctx in enumerate(protocol["schedule"], 1)
    for ev in contexts]
"""
        subprocess.check_output([sys.executable, "-B", "-c", probe, str(queue.EXPERIMENTS_DIR)], cwd=VENDOR)

    def test_queue_order_identity_and_dependencies(self):
        jobs = list(queue.plan([8, 5]))
        self.assertEqual(jobs, [
            ("clean2000", 8, None), ("clean2000", 5, None),
            ("clean60000", 8, None), ("clean60000", 5, None),
            ("static50", 8, None), ("fgsm50", 8, None), ("frozen50", 8, None),
            ("static50", 5, None), ("fgsm50", 5, None), ("frozen50", 5, None),
            ("switch512", 8, None), ("switch512", 5, None),
            ("switch60000", 8, None), ("switch60000", 5, None),
        ])
        for ablations, total in ((False, 140), (True, 240)):
            jobs = list(queue.plan(range(5, 25), ablations))
            self.assertEqual(len(jobs), total)
            self.assertEqual(len({queue.key(*job) for job in jobs}), total)
        self.assertEqual(list(queue.plan([5], True)), [
            (stage, 5, model) for model in ABLATIONS
            for stage in ("static50", "fgsm50", "switch60000")
        ])
        self.assertEqual(queue.key("static50", 5, ABLATIONS[0]), "static50-seed05-pc_memory_K2")
        self.assertEqual(queue.models_for("switch512", None), ("pc_K0", "full_astro_pc", "passive_astro_pc"))
        self.assertEqual(queue.models_for("static50", None), ("pc_K0", "full_astro_pc"))
        testing, attempt, static = Path("testing"), Path("attempt"), Path("accepted", "data")
        fgsm = queue.command("fgsm50", 5, testing, attempt, static, ABLATIONS[1])
        self.assertEqual(fgsm[0], testing / "training" / "vendor" / "exp_fgsm.py")
        self.assertEqual(fgsm[fgsm.index("--trained_dir") + 1], static)
        self.assertEqual(fgsm[fgsm.index("--variants") + 1], "astro_gain_only")
        frozen = queue.command("frozen50", 5, testing, attempt, static)
        self.assertEqual(frozen[-2:], [static / "runs" / f"{m}__seed5" for m in queue.PAIR])

    def test_reject_incomplete_duplicate_wrong_seed_and_nonfinite_grid(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "frozen_epoch50.csv"
            rows = [f"5,{m}__seed5,50,{s},0.2,0.95,{60000 if s == 'train' else 10000}\n"
                    for m in ("pc_K0", "full_astro_pc") for s in ("train", "test")]
            header = "seed,run,epoch,split,frozen_ce,accuracy,n\n"
            path.write_text(header + "".join(rows), encoding="utf-8")
            self.assertEqual(queue.results("frozen50", 5, path.parent), [path])
            for bad in (rows[:-1], rows[:-1] + [rows[0]],
                        [rows[0].replace("5,", "6,", 1), *rows[1:]],
                        [rows[0].replace("0.2", "nan"), *rows[1:]]):
                path.write_text(header + "".join(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    queue.results("frozen50", 5, path.parent)

    def test_interrupted_ablation_copy_retry_and_receipt(self):
        variant = ABLATIONS[0]
        task = ("static50", 5, variant)
        name = queue.key(*task)
        run = Path("data", "runs", f"{variant}__seed5")
        checkpoint = run / "checkpoints" / "checkpoint_last.pt"
        with TemporaryDirectory() as tmp, synthetic_bundle(ablations=True) as bundle:
            out = Path(tmp)
            (out / "environment.json").write_text("{}", encoding="utf-8")
            folder = out / "tasks" / name
            previous = folder / "attempt-old" / checkpoint
            previous.parent.mkdir(parents=True)
            previous.write_bytes(b"interrupted")
            with ZipFile(BytesIO(bundle.read(f"queue/{name}.zip"))) as archive:
                archive.extractall(folder / "attempt-old")
            config = previous.parents[1] / "config.json"
            config.write_text(json.dumps(dict(json.loads(config.read_text()), mnist_root="./data")))
            (previous.parents[1] / "status.json").write_text(json.dumps(dict(
                run_name=run.name, seed=5, status="interrupted", last_completed_epoch=15)))
            incomplete = folder / "attempt-incomplete" / checkpoint
            incomplete.parent.mkdir(parents=True)
            incomplete.touch()
            corrupt = folder / "attempt-corrupt" / checkpoint
            corrupt.parent.mkdir(parents=True)
            corrupt.write_bytes(b"bad RNG")
            (corrupt.parents[1] / "config.json").write_bytes(config.read_bytes())
            (corrupt.parents[1] / "status.json").write_text(json.dumps(dict(
                run_name=run.name, seed=5, status="interrupted", last_completed_epoch=20)))
            attempts = []

            def check(data, seed, models, *, resume):
                if (data.parent / checkpoint).read_bytes() == b"bad RNG":
                    raise ValueError("Missing sampler RNG")

            def simulate(args, attempt, report):
                attempts.append(attempt)
                if len(attempts) == 1:
                    self.assertEqual((attempt / checkpoint).read_bytes(), b"interrupted")
                    raise RuntimeError("simulated failure")
                self.assertFalse((attempt / checkpoint).exists())
                (attempt / checkpoint).parent.mkdir(parents=True)
                (attempt / checkpoint).write_bytes(b"finished")
                with ZipFile(BytesIO(bundle.read(f"queue/{name}.zip"))) as archive:
                    archive.extractall(attempt)

            # Never launch a worker or access a real queue directory.
            with patch.object(queue, "plan", return_value=[task]), \
                    patch.object(queue, "check_static_state", side_effect=check), \
                    patch.object(queue, "execute", side_effect=simulate), patch("builtins.print"):
                self.assertEqual(queue.run_tasks(out, out, [5], True), 0)
                self.assertEqual(queue.run_tasks(out, out, [5], True), 0)
                self.assertEqual(len(attempts), 2)
                self.assertEqual(previous.read_bytes(), b"interrupted")
                self.assertEqual(corrupt.read_bytes(), b"bad RNG")
                receipt = json.loads((folder / "completed.json").read_text())
                self.assertEqual(receipt["attempt"], attempts[1].name)
                archive = out / "archives" / f"{name}.zip"
                with ZipFile(archive) as saved:
                    self.assertIn("environment.json", saved.namelist())
                    self.assertNotIn(checkpoint.as_posix(), saved.namelist())
                archive.rename(out / "unavailable.zip")
                with self.assertRaisesRegex(ValueError, name):
                    queue.run_tasks(out, out, [5], True)

    def test_switching_signed_changes_and_forgetting(self):
        rows = [
            {"block_index": b, "trained_context": trained, "eval_context": c,
             "test_acc": 0.8 if trained == c else 0.6}
            for b, trained in enumerate(queue.CONTEXTS * 3, 1) for c in queue.CONTEXTS
        ]
        result = context_endpoints(rows)
        self.assertEqual(result["final_mean_accuracy_pp"], 64)
        self.assertEqual(result["final_worst_accuracy_pp"], 60)
        self.assertEqual(result["mean_final_forgetting_pp"], 16)
        self.assertEqual(result["mean_entered_context_change_pp"], 20)
        self.assertEqual(result["mean_other_context_drop_pp"], 5)
        self.assertAlmostEqual(result["mean_off_context_event_forgetting_pp"], 1000 / 56)
        rows[-1]["trained_context"] = "clean"
        with self.assertRaises(ValueError):
            context_endpoints(rows)

    def test_rebound_below_previous_maximum_is_not_a_signed_drop(self):
        rows = [dict(seed=1, model_name="pc_K0", model_label="PC", block_index=b,
                     trained_context=trained, eval_context=c,
                     test_acc=({1: .9, 2: .6}.get(b, .8) if c == "clean" else .7))
                for b, trained in enumerate(queue.CONTEXTS * 3, 1) for c in queue.CONTEXTS]
        actual = context_endpoints(rows)
        # 12 off-context evaluations of clean: one drop of .3 and 11 gaps of .1.
        self.assertEqual(sum(r["trained_context"] != r["eval_context"] for r in rows[5:]), 56)
        self.assertAlmostEqual(actual["mean_off_context_event_forgetting_pp"], 140 / 56)
        self.assertAlmostEqual(actual["mean_final_forgetting_pp"], 2)
        self.assertAlmostEqual(actual["mean_other_context_drop_pp"], 10 / 56)
        self.assertAlmostEqual(actual["mean_entered_context_change_pp"], 0)

    def test_effective_switching_adapter_preserves_disabled_variants(self):
        from types import SimpleNamespace
        from reproduction.experiments import switch_protocol

        def variants(base):
            return [dict(overrides=dict(astro_controller_state_coupling_enabled=enabled,
                                        astro_controller_state_coupling_strength=.75)) for enabled in (False, True)]

        stage = SimpleNamespace(variant_specs=variants, make_context_loaders=lambda **_: None)
        switch_protocol.install(stage)
        base = SimpleNamespace(astro_controller_state_coupling_strength=.5)
        off, on = stage.variant_specs(base)
        self.assertFalse(off["overrides"]["astro_controller_state_coupling_enabled"])
        self.assertEqual(on["overrides"]["astro_controller_state_coupling_strength"], .5)
