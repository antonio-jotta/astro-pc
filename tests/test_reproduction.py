"""Public checkout: no external repository, MNIST cache, CUDA or training."""

import csv
from contextlib import redirect_stdout
import gzip
import hashlib
import json
import os
import re
import shutil
from io import BytesIO, StringIO
from zipfile import ZipFile

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from astropc import cli, datasets
from astropc.analysis import measurements, paper
from astropc.analysis import supplement
from panel_fixtures import bundle as synthetic_bundle, task as synthetic_task


class ReproductionTests(unittest.TestCase):
    def check_index(self, out, meta, order):
        self.assertIn("index.html", meta["outputs"])
        html = (out / "index.html").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r'<article id="([^"]+)"', html), order)
        self.assertEqual(re.findall(r'<a href="#((?:figure|table)-[^"]+)"', html), order)
        for link in re.findall(r'(?:src|href)="([^"]+)"', html):
            if link.startswith("#"):
                self.assertIn(f'id="{link[1:]}"', html)
            else:
                self.assertIn(link, [*meta["outputs"], "reconstruction.json"])
                self.assertTrue((out / link).is_file(), link)
        return html

    def test_paper_index_upgrades_a_report_and_preserves_unmanaged_files(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            stage, out = Path(tmp) / "stage", Path(tmp) / "report"
            stage.mkdir()
            out.mkdir()
            result = dict(section="paper", mode="local runs only", source=tmp, partial=True)
            marker = out / "reconstruction.json"
            marker.write_text(json.dumps(dict(result, outputs=[])))
            index = out / "index.html"
            index.write_text("custom page")
            with self.assertRaisesRegex(ValueError, "Existing unmarked result"):
                paper.publish(stage, out, result)
            self.assertEqual(index.read_text(), "custom page")
            index.unlink()
            table = stage / "table3.csv"
            table.write_text("variant,test_accuracy_pct\n<script>,69.70703125\n")
            paper.publish(stage, out, result)
            html = self.check_index(out, json.loads(marker.read_text()), ["table-3"])
            self.assertIn("&lt;script&gt;", html)
            self.assertIn('title="69.70703125"', html)
            self.assertIn(">69.707<", html)
            self.assertNotIn(tmp, html)
            table.write_text("variant,test_accuracy_pct\nPC,70\n")
            paper.publish(stage, out, result)
            self.assertNotIn("&lt;script&gt;", index.read_text(encoding="utf-8"))

    def test_idx_reuse_and_integrity(self):
        compressed = gzip.compress(b"idx")
        name = "train.gz"
        with TemporaryDirectory() as tmp, patch.dict(datasets.MD5, {name: hashlib.md5(compressed).hexdigest()}, clear=True):
            raw = Path(tmp)
            archive = raw / name
            archive.write_bytes(compressed)
            idx = archive.with_suffix("")
            datasets.prepare_mnist(raw)
            self.assertEqual(idx.read_bytes(), b"idx")
            idx.write_bytes(b"keep")
            with self.assertRaisesRegex(ValueError, "IDX differs"):
                datasets.prepare_mnist(raw)
            self.assertEqual(idx.read_bytes(), b"keep")
            archive.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Invalid MNIST archive"):
                datasets.prepare_mnist(raw)
            self.assertEqual(archive.read_bytes(), b"bad")

    def test_idx_verification_rejects_shadowing_torchvision_cache(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "processed").mkdir()
            for name in ("training.pt", "test.pt"):
                (root / "processed" / name).write_bytes(b"processed")
            with patch.dict(datasets.MD5, clear=True), self.assertRaisesRegex(ValueError, "processed"):
                datasets.prepare_mnist(root / "raw")
            self.assertFalse((root / "raw").exists())

    def test_smoothing_uses_diagnostic_coupling_and_rejects_old_runs_before_training(self):
        from dataclasses import asdict
        from astropc.analysis import xor

        with TemporaryDirectory() as tmp, patch("astropc.core.training.main") as train, \
                patch("torch.set_num_threads"):
            root = Path(tmp)
            xor.train_smoothing(root)
            runs = [call.kwargs for call in train.call_args_list]
            self.assertEqual([run["cfg"].astro_controller_state_smoothing for run in runs], [.25, .5, 1.])
            for run in runs:
                cfg = run["cfg"]
                self.assertTrue(cfg.astro_controller_state_coupling_enabled)
                self.assertEqual(cfg.astro_controller_state_coupling_strength, .5)
                self.assertFalse(cfg.phago_enabled)

            # A stale last rate must block the whole sweep, including the first rate.
            train.reset_mock()
            last = root / runs[-1]["run_name"]
            last.mkdir()
            path = last / "config.json"
            old = dict(asdict(runs[-1]["cfg"]), astro_controller_state_coupling_strength=.1)
            path.write_text(json.dumps(old, default=str))
            with self.assertRaisesRegex(ValueError, "coupling_strength"):
                xor.train_smoothing(root)
            train.assert_not_called()
            self.assertEqual(json.loads(path.read_text())["astro_controller_state_coupling_strength"], .1)

    def test_distributed_sources(self):
        paper.verify_code()

    @unittest.skipUnless(os.getenv("ASTROPC_SHEET"), "Set ASTROPC_SHEET to check the replay index")
    def test_sheet_replay_references(self):
        sheet = Path(os.environ["ASTROPC_SHEET"])
        if sheet.is_file():
            with ZipFile(sheet) as archive:
                index = archive.read(f"{measurements.ROOT_NAME}/manifest.csv").decode("utf-8-sig")
        else:
            index = (sheet / "manifest.csv").read_text(encoding="utf-8-sig")
        entries = [row["paper"] for row in csv.DictReader(StringIO(index))
                   if row["file"].startswith("mnist/replay/") and not row["file"].endswith(".npz")]
        self.assertEqual(len(entries), 11)
        self.assertEqual(set(entries), {"Table 5 (article Table 6, section 5.4.2)"})

    @unittest.skipUnless(os.getenv("ASTROPC_SHEET"), "Set ASTROPC_SHEET to test Supplementary Data Sheet 1")
    def test_reconstruct_paper_without_mnist_or_training(self):
        with TemporaryDirectory() as tmp, patch.object(cli, "prepare_mnist", side_effect=AssertionError):
            out = Path(tmp) / "results"
            with redirect_stdout(StringIO()):
                paper.reference_report(Path(os.environ["ASTROPC_SHEET"]), out, "paper")
            meta = json.loads((out / "reconstruction.json").read_text())
            self.assertEqual((meta["switching_runs"], meta["switching_evaluations"]), (250, 18750))
            self.assertEqual(meta["switching_coupling"], .5)
            self.assertEqual(meta["s1"]["coupling"], meta["xor"]["coupling"])
            self.assertEqual(meta["s1"]["coupling"], .5)
            gains = paper.read_csv(out / "s1/batch_gain_mean_rolling.csv")
            self.assertEqual(len(gains), 800)
            for rate, step, gain in (("0.25", 67, 1.192), ("0.5", 59, 1.187), ("1", 57, 1.157)):
                self.assertTrue(all(not row[rate] for row in gains[:9]))
                peak = max(gains[9:], key=lambda row: float(row[rate]))
                self.assertEqual(int(peak["minibatch"]), step)
                self.assertAlmostEqual(float(peak[rate]), gain, places=3)
            self.assertEqual(set(meta["verified_tables"]), set(supplement.TABLE_KEYS) | {"12", "S10"})
            self.assertEqual(meta["mnist-step-size"]["selected_rate"], 0.45)
            exports = {"sources.csv", "per_seed.csv", "epochs.csv", "curve_summary.csv",
                       "contrasts.csv", "decomposition.csv", "decomposition_per_seed.csv", "table10.csv"}
            self.assertTrue(exports <= set(meta["outputs"]))
            self.assertEqual(len(list(out.glob("table*.csv"))), 18)
            order = [*(f"figure-{n}" for n in range(1, 6)), *(f"table-{n}" for n in range(3, 11)),
                     "figure-6", "table-11", "table-12", "figure-s1",
                     *(f"table-s{n}" for n in range(1, 7)), "figure-s2", "table-s9", "table-s10"]
            html = self.check_index(out, meta, order)
            self.assertIn("Verified data sheet", html)
            self.assertIn('src="context_windows.png"', html)
            self.assertIn('href="context_windows.pdf"', html)
            self.assertEqual(html.count("<table "), 18)
            for path in out.glob("table*.csv"):
                self.assertIn(f'href="{path.name}"', html)
            self.assertEqual(len(paper.read_csv(out / "ablations_contrasts.csv")), 30)
            points = paper.read_csv(out / "figure_06.csv")
            self.assertEqual(len(points), 24)
            for point in points:
                lower, upper = (-.2, .6) if point["panel"] == "A" else (-.4, 1.8)
                self.assertTrue(lower <= float(point["lo"]) <= float(point["delta"]) <= float(point["hi"]) <= upper)
            self.assertEqual(meta["selected_mnist_memory"], 2)
            self.assertEqual(len(paper.read_csv(out / "switching_seed_metrics.csv")), 250)
            self.assertEqual(len(paper.read_csv(out / "table12.csv")), 121)
            self.assertIn("budget", paper.read_csv(out / "table6.csv")[0])
            self.assertEqual(len(paper.read_csv(out / "s2/curves.csv")), 100)
            self.assertEqual(len(list(out.rglob("*.pdf"))), 13)
            self.assertFalse(any(out.rglob("*.pt")))
            self.assertEqual(json.loads((out / "mcnemar.json").read_text())["exact_two_sided_p"], .375)

    @unittest.skipUnless(os.getenv("ASTROPC_SHEET"), "Set ASTROPC_SHEET to test the published CSV export")
    def test_published_switching_export_matches_the_verified_sheet(self):
        from astropc.analysis import local

        with measurements.inputs(Path(os.environ["ASTROPC_SHEET"])) as (root, _):
            folder = root / "mnist/switching"
            verified, exported = local.Panel(), local.Panel()
            supplement._switching(folder, verified)
            groups = local.switching_export(folder, exported)
            self.assertEqual(len(groups), 250)
            self.assertEqual(sum(map(len, groups.values())), 18750)
            self.assertEqual(exported.sources[str((folder / "evaluations.csv").resolve())],
                             verified.sources["mnist/switching/evaluations.csv"])
            for (stage, seed, model), rows in groups.items():
                exported.ingest_models(stage, seed, (model,), rows)
            self.assertEqual(exported.values, verified.values)
            self.assertEqual(exported.obs.values, verified.obs.values)
            self.assertEqual(exported.visits, verified.visits)

    def test_sheet_rejects_repeated_gaussian_test_noise(self):
        protocol = dict(seeds=list(range(25)), schedule=list(supplement.queue.CONTEXTS) * 3,
                        epochs_per_block=2, batch_size=64, hidden=[256, 256, 256, 128],
                        inference_steps=50, state_coupling_strength=.5,
                        models_with_coupling=list(supplement.SEVEN[3:]),
                        models_without_coupling=list(supplement.SEVEN[:3]),
                        corruption_parameters=dict(brightness_delta=.25, gaussian_std=.275,
                                                   motion_kernel=11, pixel_size=5),
                        switch60000=dict(models=list(supplement.SEVEN), train_images=60000,
                                         test_images=10000, updates_per_block=1876,
                                         noise_train="seed + 34000 + position",
                                         noise_test="seed + 35000 + position"))
        with patch.object(supplement.records, "read_record", return_value=protocol):
            with self.assertRaisesRegex(ValueError, "noise_test"):
                supplement._switching(Path("."), None)

    def test_reference_checks_reject_bad_names_metadata_and_npz(self):
        for names in (["../escape"], ["/root"], ["f", "f"], ["X", "x"], ["a//b"], ["C:/out"], ["a\\b"]):
            with self.assertRaises(ValueError):
                measurements._names(names)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in measurements.HEADERS:
                (root / name).write_text("{}")
            with self.assertRaisesRegex(ValueError, "schema"):
                with measurements.inputs(root):
                    self.fail("Incomplete data accepted")
        import numpy as np
        for array in (np.zeros((95, 5), np.float32), np.zeros((96, 5), object)):
            raw = BytesIO()
            np.savez(raw, gains=array, removals=np.empty((0, 3), np.int32))
            with self.assertRaises(ValueError):
                measurements._schedule(raw.getvalue(), "short/example.npz")

    def test_zip_rejects_bad_roots_paths_and_duplicate_members(self):
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "sheet.zip"
            for names, message in ((["manifest.json"], "root"),
                                   (["Astro-PC-data/../escape"], "Unsafe"),
                                   (["Astro-PC-data/Test", "Astro-PC-data/test"], "Duplicate"),
                                   (["Astro-PC-data/manifest.json"], "size or checksum")):
                with ZipFile(archive, "w") as bundle:
                    for name in names:
                        bundle.writestr(name, b"{}")
                with self.assertRaisesRegex(ValueError, message):
                    with measurements.inputs(archive):
                        self.fail("Invalid ZIP accepted")

    def test_controls_cannot_fill_missing_or_changed_observations(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "control.csv"
            path.write_text("i,x\n1,0.2\n2,0.4\n")
            for rows in ([dict(i=1, x=.2)], [dict(i=1, x=.2), dict(i=1, x=.4)],
                         [dict(i=1, x=.2), dict(i=2, x=.4001)]):
                with self.assertRaises(ValueError):
                    supplement.compare(rows, path, "i")

    def test_reference_pruning_checks_all_layers_and_zero_epochs(self):
        import pandas as pd
        from astropc.analysis.xor import check_reference, removals

        data = pd.DataFrame(0, index=range(1, 801), columns=range(1, 5))
        for e, v in [(3, [0, 1, 2, 1]), (4, [0, 1, 0, 0]), (6, [1, 0, 0, 0]), (8, [0, 1, 1, 0])]:
            data.loc[e * 16] = v
        values = removals(data)
        check_reference(values)
        for col in ("total", "layer_1", "layer_4"):
            changed = values.copy()
            changed.loc[50, col] = 1
            with self.assertRaisesRegex(ValueError, "5D"):
                check_reference(changed)
        values.loc[3, ["layer_2", "layer_3"]] = [2, 1]
        with self.assertRaisesRegex(ValueError, "5D"):
            check_reference(values)

    def test_local_summary_uses_records_not_an_existing_table(self):
        with TemporaryDirectory() as tmp, synthetic_bundle() as bundle:
            base = Path(tmp)
            (base / "table10.csv").write_text("deliberately invalid")
            for seed in (5, 6):
                with ZipFile(BytesIO(bundle.read(f"queue/clean2000-seed{seed:02}.zip"))) as archive:
                    archive.extractall(base / "clean2000" / f"seed-{seed}")
            out = base / "analysis"
            with redirect_stdout(StringIO()), patch.object(paper, "verify_code", side_effect=AssertionError):
                paper.local_report(base, out, "matched25")
            manifest = json.loads((out / "reconstruction.json").read_text())
            self.assertTrue(manifest["partial"])
            self.assertEqual(manifest["missing"]["switch512"]["seeds"], list(range(25)))
            self.assertEqual(manifest["completed_seeds"]["clean2000"], [5, 6])
            self.assertFalse((out / "index.html").exists())
            self.assertFalse((out / "table10.csv").exists())
            rows = paper.read_csv(out / "table4.csv")
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(r["n"] == "2" and r["lo"] and r["hi"] and r["p_t_holm"] for r in rows))
            with ZipFile(BytesIO(bundle.read("queue/switch512-seed05.zip"))) as archive:
                archive.extractall(base / "switch512/seed-5")
            config = base / "switch512/seed-5/data/protocol.json"
            config.write_text(json.dumps(dict(json.loads(config.read_text()), coupling=.75)))
            with self.assertRaisesRegex(ValueError, "coupling"):
                paper.local_report(base, out, "matched25")

    def test_reference_package_rejects_wrong_checksum(self):
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "measurements.zip"
            with ZipFile(archive, "w") as bundle:
                bundle.writestr("Astro-PC-data/manifest.json", "{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                with measurements.inputs(archive):
                    self.fail("An unverified reference package was accepted")

    def test_local_report_never_uses_available_reference_data(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "report"
            with redirect_stdout(StringIO()), patch.object(paper, "reference_report", side_effect=AssertionError):
                paper.local_report(root, out, "paper")
            manifest = json.loads((out / "reconstruction.json").read_text())
            self.assertTrue(manifest["partial"])
            self.assertEqual(manifest["missing"]["mnist-step-size"]["tables"], ["5", "S10"])
            self.assertEqual(manifest["mode"], "local runs only")
            html = self.check_index(out, manifest, ["figure-1", "figure-2", "figure-3"])
            self.assertIn("Partial report", html)
            self.assertNotIn("Verified data sheet", html)
            self.assertNotIn("<table ", html)
            self.assertEqual(manifest["missing"]["switch512"]["seeds"][:5], list(range(5)))
            self.assertFalse(any(out.glob("table*.csv")))
            self.assertFalse((out / "s2").exists())
            for stem in ("fractional_memory_vary_rho_K2", "fractional_memory_vary_K_rho085"):
                rows = paper.read_csv(out / "figure3" / (stem + ".csv"))
                self.assertTrue(all(abs(float(v) - 1) < 1e-12 for k, v in rows[-1].items() if k != "t"))

    def test_step_size_tables_use_paired_measurements_and_reject_a_changed_selection(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), patch.object(cli, "prepare_mnist") as fetch:
            root = Path(tmp)
            out = root / "offline"
            self.assertEqual(cli.main(["report", "mnist-step-size", "--output", str(out)]), 0)
            fetch.assert_not_called()
            study = json.loads((out / "step_size_report.json").read_text())
            self.assertEqual((study["pilot_fits"], study["evaluation_fits"], study["selected_rate"]), (64, 200, .45))
            self.assertTrue(study["manifest_sha256"])
            self.assertEqual(len(paper.read_csv(out / "followup/metrics_A_to_H.csv")), 1600)
            rows = paper.read_csv(out / "table5.csv")
            self.assertEqual([r["arm"] for r in rows], list("ABHCDEFG"))
            self.assertEqual([round(float(r["test_accuracy_pct"]), 4) for r in rows],
                             [82.2564, 82.3020, 82.5376, 82.5320, 87.0688, 88.2124, 88.2148, 88.2164])
            contrasts = paper.read_csv(out / "table_s10.csv")
            self.assertEqual([r["contrast"] for r in contrasts], ["B-A", "H-B", "C-H", "C-A", "E-D", "F-E", "G-F", "G-D"])
            self.assertEqual([round(float(r["mean_diff"]), 4) for r in contrasts],
                             [.0456, .2356, -.0056, .2756, 1.1436, .0024, .0016, 1.1476])

            # Local reports must recompute from raw data even if no summaries exist.
            study = root / "mnist-step-size"
            for group in cli.runners.rate_inputs(cli.runners.RATE_DATA):
                for src in group:
                    dest = study / src.relative_to(cli.runners.RATE_DATA)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dest)
            report = root / "report"
            paper.local_report(root, report, "paper")
            meta = json.loads((report / "reconstruction.json").read_text())
            self.assertIsNone(meta["mnist-step-size"]["manifest_sha256"])
            self.assertNotIn("mnist-step-size", meta["missing"])
            self.check_index(report, meta, ["figure-1", "figure-2", "figure-3", "table-5", "table-s10"])
            for name in ("table5.csv", "table_s10.csv"):
                self.assertEqual((report / name).read_bytes(), (out / name).read_bytes())
            selection = study / "base/selection.json"
            selection.write_text(json.dumps(dict(json.loads(selection.read_text()), selected_rate=0.075)))
            from subprocess import CalledProcessError
            with self.assertRaises(CalledProcessError):
                paper.revised_tables(root / "bad", {"missing": {}}, local=root)

    def test_switching_export_is_not_an_xor_study(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "protocol.json").write_text(json.dumps({"inference_steps": 50}))
            (root / "seed_metrics.csv").write_text("stage,model,seed\n")
            result = {"missing": {}}
            with patch.object(paper, "illustrations"), patch.object(paper, "run", side_effect=AssertionError):
                paper.local_companions(root, root / "report", "paper", result)
            for name in ("xor-distractors", "xor-sweep"):
                self.assertIn(name, result["missing"])

    def test_local_switches_require_seeds_zero_to_four_and_rebuild_returns(self):
        from reproduction.experiments import run_experiments as queue

        with TemporaryDirectory() as tmp, synthetic_bundle() as templates:
            root = Path(tmp)
            for stage in ("switch60000", "switch512"):
                small = stage == "switch512"
                manifest = "protocol.json" if small else "context_manifest.json"
                # Only the manifest structure is reused. Every observation below is synthetic.
                with ZipFile(BytesIO(templates.read(f"queue/{stage}-seed05.zip"))) as bundle:
                    protocol = json.loads(bundle.read("data/" + manifest))
                if small:
                    protocol["coupling"] = .5
                else:
                    for spec in protocol["variants"]:
                        if spec["overrides"]["astro_controller_state_coupling_enabled"]:
                            spec["overrides"]["astro_controller_state_coupling_strength"] = .5
                for seed in [*range(5, 25), *range(5)]:
                    if small and seed == 0:
                        with redirect_stdout(StringIO()):
                            paper.local_report(root, root / "partial", "returns")
                        marker = json.loads((root / "partial/reconstruction.json").read_text())
                        self.assertEqual(marker["missing"]["switch512"]["seeds"], list(range(5)))
                        self.assertFalse((root / "partial/context_windows.pdf").exists())
                    folder = root / stage / f"seed-{seed}" / "data"
                    folder.mkdir(parents=True)
                    if not small:
                        protocol["seeds"] = [seed]
                        protocol["base_config"]["seed"] = seed
                    (folder / manifest).write_text(json.dumps(protocol))
                    observations = []
                    for model in queue.THREE:
                        for b, trained in enumerate(queue.CONTEXTS * 3, 1):
                            for c in queue.CONTEXTS:
                                n = 700 + seed + b + (model == "full_astro_pc") * (seed % 2 + 1)
                                observations.append(dict(seed=seed, model_name=model, block_index=b,
                                                         trained_context=trained, eval_context=c,
                                                         test_acc=n/1000, correct=n, n_test=1000,
                                                         test_loss=.5, global_epoch=2*b))
                    file = f"context_seed_{seed}.csv" if small else "context_eval_metrics.csv"
                    paper.write_csv(folder / file, observations, 225)
            dest = root / "result"
            with redirect_stdout(StringIO()):
                paper.local_report(root, dest, "returns")
            self.assertTrue((dest / "context_windows.pdf").is_file())
            self.assertEqual(len(paper.read_csv(dest / "table_s2.csv")), 12)
            self.assertEqual(len(paper.read_csv(dest / "decomposition_per_seed.csv")), 150)
            self.assertFalse(json.loads((dest / "reconstruction.json").read_text())["partial"])
            rows = paper.read_csv(dest / "table9.csv")
            self.assertEqual(len(rows), 24)
            self.assertTrue(all(r["n"] == "25" and r["p_flip_holm"] for r in rows))

    def test_joint_and_split_switching_grids_have_the_same_models(self):
        from astropc.analysis import local

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            stage = "switch60000"
            for seed, models in ((0, local.SEVEN), (1, local.queue.THREE)):
                with ZipFile(BytesIO(synthetic_task(stage, seed, models=models))) as archive:
                    archive.extractall(root / stage / f"seed-{seed}")
            for variant in local.queue.ABLATIONS:
                with ZipFile(BytesIO(synthetic_task(stage, 1, variant))) as archive:
                    archive.extractall(root / variant / stage / "seed-1")
            for section in ("returns", "matched25", "mnist-ablations", "paper"):
                out = root / section
                out.mkdir()
                result = {"missing": {}}
                local.analyze(root, out, section, result, (), ())
                self.assertEqual(result["completed_seeds"][stage], [0, 1])
                include = section in ("paper", "mnist-ablations")
                expected = local.SEVEN if include else local.queue.THREE
                rows = paper.read_csv(out / "switching_seed_metrics.csv")
                self.assertEqual(len(rows), len(expected) * 2)
                for seed in range(2):
                    self.assertEqual({r["model"] for r in rows if int(r["seed"]) == seed}, set(expected))
                if include:
                    for variant in local.queue.ABLATIONS:
                        self.assertEqual(result["missing"][stage + " " + variant], list(range(2, 25)))
            with ZipFile(BytesIO(synthetic_task(stage, 0, local.queue.ABLATIONS[0]))) as archive:
                archive.extractall(root / local.queue.ABLATIONS[0] / stage / "seed-0")
            with self.assertRaisesRegex(ValueError, "Multiple switching sources"):
                paper.local_report(root, root / "duplicate", "mnist-ablations")

    def test_returns_checks_every_variant_in_the_joint_switching_grid(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(BytesIO(synthetic_task("switch60000", 0, models=supplement.SEVEN))) as archive:
                archive.extractall(root / "switch60000/seed-0")
            data = root / "switch60000/seed-0/data"
            manifest = data / "context_manifest.json"
            original = json.loads(manifest.read_text())
            changed = json.loads(manifest.read_text())
            changed["context_info"]["gaussian_noise"]["test_noise_seed"] = "seed + 35000 + position"
            manifest.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "Gaussian test noise"):
                paper.local_report(root, root / "report", "returns")
            manifest.write_text(json.dumps(original))
            metrics = data / "context_eval_metrics.csv"
            rows = paper.read_csv(metrics)
            self.assertEqual(rows.pop(75)["model_name"], "pc_memory_K2")
            paper.write_csv(metrics, rows, 524)
            with self.assertRaisesRegex(ValueError, "Incomplete or duplicate grid"):
                paper.local_report(root, root / "report", "returns")

    def test_local_switching_exports_require_noise_rules_and_matching_checksum(self):
        from astropc.analysis import local

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "all25.csv"
            metadata = root / "protocol.json"
            rows = [dict(stage="switch60000", seed=0, model_name="pc_K0", block_index=b,
                         trained_context=c, eval_context=k, test_acc=.75, test_loss=.5, coupling="off")
                    for b, c in enumerate(local.queue.CONTEXTS * 3, 1) for k in local.queue.CONTEXTS]
            paper.write_csv(path, rows, 75)
            with self.assertRaisesRegex(ValueError, "protocol.json"):
                local.switching_export(root, local.Panel())
            metadata.write_text(json.dumps({"switch60000": {"noise_test": local.TEST_NOISE_RULE}}))
            with self.assertRaisesRegex(ValueError, "evaluations_sha256"):
                local.switching_export(root, local.Panel())
            protocol = dict(evaluations_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            switch60000=dict(noise_train="seed + 34000 + position",
                                             noise_test="seed + 35000 + position"))
            metadata.write_text(json.dumps(protocol))
            with self.assertRaisesRegex(ValueError, "noise_test"):
                local.switching_export(root, local.Panel())
            protocol["switch60000"]["noise_test"] = local.TEST_NOISE_RULE
            metadata.write_text(json.dumps(protocol))
            panel = local.Panel()
            self.assertEqual(len(local.switching_export(root, panel)), 1)
            self.assertEqual(set(panel.sources), {str(p.resolve()) for p in (metadata, path)})
            rows[0]["test_acc"] = .71
            paper.write_csv(path, rows, 75)
            with self.assertRaisesRegex(ValueError, "evaluations_sha256"):
                local.switching_export(root, panel)

    def test_consolidated_switches_keep_missing_methods_and_protocols_explicit(self):
        from reproduction.experiments import run_experiments as queue

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            out = root / "report"
            observations = [
                dict(stage="switch512", seed=seed, model_name=model, block_index=b, trained_context=c,
                     eval_context=k, test_acc=.6 + seed/1000, test_loss=.5,
                     coupling="off" if model == "pc_K0" else "0.5")
                for seed in range(25) for model in queue.THREE if seed >= 5 or model == "pc_K0"
                for b, c in enumerate(queue.CONTEXTS * 3, 1) for k in queue.CONTEXTS
            ]
            path = root / "evaluations.csv"
            def save(rows):
                paper.write_csv(path, rows, len(rows))
                protocol = dict(evaluations_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                switch512=dict(noise_train="941123 + 34000 + position",
                                               noise_test="942123 + 34000 + position"))
                (root / "protocol.json").write_text(json.dumps(protocol))

            save(observations)
            paper.local_report(root, out, "returns")
            marker = json.loads((out / "reconstruction.json").read_text())
            self.assertTrue(marker["partial"])
            self.assertEqual(marker["missing"]["switch512 missing models by seed"],
                             {str(s): list(queue.THREE[1:]) for s in range(5)})
            self.assertEqual(marker["completed_seeds"]["switch512"], list(range(5, 25)))
            self.assertFalse((out / "context_windows.pdf").exists())
            self.assertEqual({row["n"] for row in paper.read_csv(out / "table9.csv")}, {"20"})
            observations[-1]["coupling"] = "0.75"
            save(observations)
            with self.assertRaisesRegex(ValueError, "coupling"):
                paper.local_report(root, out, "returns")
            save(observations[:-1])
            with self.assertRaisesRegex(ValueError, "grid"):
                paper.local_report(root, out, "returns")

    def test_local_table10_and_figure_s2_use_all_matched_observations(self):
        from astropc.analysis.local import Panel
        from reproduction.paper import matched

        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            panel = Panel()
            for s in range(25):
                for m, shift in (("PC", 0), ("Astro-PC", 1), ("Passive", 2)):
                    for k in ("final_mean_accuracy_pp", "final_worst_accuracy_pp", "mean_final_forgetting_pp"):
                        panel.put("switch60000", k, m, s, 5 + shift + (s % 2) * shift)
                    if m != "Passive":
                        for k in ("clean_accuracy_pp", "mean_corrupted_accuracy_pp"):
                            panel.put("static50", k, m, s, 95 + (s % 2) * shift)
                        panel.put("fgsm50", "fgsm_ce_005", m, s, 1 + shift * (s % 3))
                        for e in range(1, 51):
                            panel.curves[s, m, e] = dict(zip(matched.CURVE_FIELDS, [.2, 95 + s/10, .1, 96 + shift]))
            panel.export(out, {k: set(range(25)) for k in ("static50", "fgsm50", "switch60000")}, {})
            rows = paper.read_csv(out / "table10.csv")
            self.assertEqual(len(rows), 9)
            self.assertTrue(all(r["p_t_holm12"] and r["p_flip_holm12"] for r in rows))
            curve = paper.read_csv(out / "s2/curves.csv")[0]
            self.assertAlmostEqual(float(curve["online_train_acc_pct_mean"]), 96.2)
            self.assertAlmostEqual(float(curve["online_train_acc_pct_sd"]), (13/24)**.5)
            self.assertTrue((out / "s2/clean_mnist_pc_astro_pc.pdf").exists())
            self.assertFalse((out / "s2/paired_epoch50.csv").exists())
