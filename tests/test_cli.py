"""CLI contracts, without CUDA, author data, network, or training subprocesses."""

from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from panel_fixtures import bundle as synthetic_bundle

from astropc import experiments, cli
from astropc.registry import OUTPUT, REGISTRY, ROOT, TESTING, VENDOR
from reproduction.experiments import run_experiments as queue

ORIGINAL = dict(implementation="original", reason="test environment")


def planned(*argv):
    args = cli.parser().parse_args(["run", *map(str, argv), "--plan"])
    args.report = args.report_only
    cli.validate_options(args.experiment, args)
    return cli.build_plan(REGISTRY[args.experiment], args)


def invoke(*argv):
    output = StringIO()
    with redirect_stdout(output), redirect_stderr(output):
        try:
            code = cli.main(list(map(str, argv)))
        except SystemExit as exc:
            code = exc.code
    return code, output.getvalue()


class CliTests(unittest.TestCase):
    def test_default_paths_keep_training_and_supplied_reports_separate(self):
        results = ROOT / "results"
        self.assertEqual(OUTPUT, results / "experiments")
        self.assertEqual(planned("paper").out, OUTPUT)
        self.assertEqual(planned("xor").out, OUTPUT / "xor")
        self.assertEqual(planned("mnist-experiments").out, OUTPUT)
        self.assertEqual(planned("mnist-static").out, OUTPUT)
        self.assertEqual(planned("mnist-ablations").out, OUTPUT / "ablations")
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sheet = ["--report-only", "--measurements", root / "sheet.zip"]
            self.assertEqual(planned("paper", *sheet).out, results / "report")
            self.assertEqual(planned("depth", *sheet).out, results / "report/sections/depth")
            local = ["--report-only", "--input", root]
            self.assertEqual(planned("paper", *local).out, root / "report")
            self.assertEqual(planned("matched25", *local).out, root / "report/matched25")
            self.assertEqual(planned("paper", *local, "--output", root / "custom").out, root / "custom")

    def test_evaluation_prefers_matching_standalone_data_in_shared_root(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            data = root / "static50/seed-5/data"
            data.mkdir(parents=True)
            (root / "ablations").mkdir()
            (root / "tasks").mkdir()
            with patch.object(experiments, "from_queue", side_effect=AssertionError):
                plan = planned("mnist-fgsm", "--seed", "5", "--input", root, "--output", root)
            self.assertTrue(any(str(data) in error for error in plan.blockers), plan.blockers)

    def test_english_catalogue_help_and_plans(self):
        for action, phrase in (
            ("run", "Preview the selection"),
            ("report", "Input data"),
            ("audit", "comparison queue"),
            ("validate", "Replay accepted tasks"),
        ):
            code, help_text = invoke(action, "--help")
            self.assertEqual(code, 0)
            self.assertIn(phrase, " ".join(help_text.split()))
        self.assertIn("Cumulative ablations", invoke("list", "mnist-ablations")[1])
        self.assertIn("coupling=0.5", invoke("list", "xor-smoothing")[1])
        with TemporaryDirectory() as tmp:
            code, plan = invoke("run", "xor", "--output", Path(tmp) / "new", "--plan", "--verbose")
            self.assertEqual(code, 0)
            self.assertIn("Selection: reference", plan)
            self.assertIn("Total: 1 task | Completed: 0", plan)
            self.assertIn("Pending: 1", plan)

    def test_queue_progress_uses_english_names(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            progress = queue.Progress(out, 2)
            progress.done = 1
            progress.update("Running", queue.TITLES["static50"], "epoch 12/50")
            report = (out / "progress.txt").read_text(encoding="utf-8")
            self.assertIn("Completed: 1/2 tasks", report)
            self.assertIn("Task: Static MNIST, 50 epochs", report)
            self.assertIn("epoch 12/50", report)

    def test_queue_preflight_records_environment_without_training(self):
        plan = planned("mnist-ablations", "--check")
        command, = plan.commands
        self.assertIn("--check", command)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            out = Path(tmp) / "queue"
            machine = {"host": "test", "gpu": "mock", "cuda": "mock"}
            with patch.object(queue, "check_machine", return_value=machine), \
                    patch.object(queue, "select_implementation", return_value=ORIGINAL), \
                    patch.object(sys, "argv", ["queue", "--out", str(out), "--check"]), \
                    patch.object(queue, "run_tasks") as run:
                self.assertEqual(queue.main(), 0)
                run.assert_not_called()
            metadata = json.loads((out / "environment.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["mnist_worker"], "original")
            self.assertFalse((out / "tasks").exists())
            self.assertEqual(invoke("run", "depth", "--check", "--plan")[0], 2)

    def test_optimized_export_requires_matching_validation_evidence(self):
        with TemporaryDirectory() as tmp, synthetic_bundle() as bundle:
            for job in queue.plan([5]):
                name = queue.key(*job) + ".zip"
                path = Path(tmp) / name
                path.write_bytes(bundle.read(f"queue/{name}"))
                if job[0] == "fgsm50":
                    with ZipFile(path, "a") as archive:
                        archive.writestr("environment.json", json.dumps(dict(
                            mnist_worker="optimized", mnist_validation="nonexistent")))
            code, text = invoke("audit", "mnist-experiments", "--seeds", "5", "--archive", tmp)
            self.assertEqual(code, 1, text)
            self.assertIn("unknown=6", text)
            self.assertIn("ERROR: fgsm50-seed05:", text)

    def test_read_only_audit_and_comparator_warnings(self):
        with TemporaryDirectory() as tmp, synthetic_bundle() as bundle:
            root = Path(tmp)
            exports = root / "archives"
            exports.mkdir()
            for job in queue.plan([5]):
                key = queue.key(*job)
                env = dict(python="3.12", torch="2.6.0+cu124", cuda="12.4", numpy="2.3.5",
                           gpu="GPU-B" if job[0] == "fgsm50" else "GPU-A")
                path = exports / f"{key}.zip"
                path.write_bytes(bundle.read(f"queue/{path.name}"))
                with ZipFile(path, "a") as archive:
                    archive.writestr("environment.json", json.dumps(env))
            key = "fgsm50-seed05"
            folder = root / "tasks" / key
            data = folder / "attempt-abc" / "data"
            data.mkdir(parents=True)
            (folder / "completed.json").write_text('{"attempt":"attempt-abc"}')
            table = data / "fgsm_mnist_raw_results.csv"
            with ZipFile(exports / f"{key}.zip") as archive:
                table.write_bytes(archive.read(f"data/{table.name}"))
            args = ("audit", "mnist-experiments", "--seeds", "5", "--results", root)
            before = {p: p.stat().st_mtime_ns for p in root.rglob("*")}
            with patch.object(queue, "check_machine", side_effect=AssertionError("preflight")), \
                    patch.object(subprocess, "run", side_effect=AssertionError("worker")):
                code, text = invoke(*args)
            self.assertEqual((code, "valid=7/7" in text), (0, True), text)
            self.assertIn("local receipts verified: 1", text)
            self.assertIn("WARNING: Comparator environments differ: gpu", text)
            self.assertEqual(before, {p: p.stat().st_mtime_ns for p in root.rglob("*")})
            code, text = invoke(*args, "--archive", exports / f"{key}.zip")
            self.assertEqual(code, 1)
            self.assertIn("Duplicate task", text)
            table.write_bytes(b"altered")
            self.assertIn("Receipt content mismatch", invoke(*args)[1])
            (exports / f"{key}.zip").write_bytes(b"broken")
            self.assertIn("not a zip file", invoke(*args)[1])

    def test_audit_rejects_changed_design_curves_and_endpoints(self):
        with TemporaryDirectory() as tmp, synthetic_bundle() as bundle:
            root = Path(tmp)
            for job in queue.plan([5]):
                name = queue.key(*job) + ".zip"
                (root / name).write_bytes(bundle.read(f"queue/{name}"))
            args = ("audit", "mnist-experiments", "--seeds", "5", "--archive", root)
            for stage, file, change, error in (
                ("static50", "runs/full_astro_pc__seed5/config.json",
                 lambda s: json.dumps({**json.loads(s), "pc_frac_memory_len": 1}), "pc_frac_memory_len"),
                ("static50", "runs/pc_K0__seed5/metrics.csv", lambda s: s.rsplit("\n", 2)[0], "Incomplete or duplicate grid"),
                ("static50", "corrupted_mnist_raw_results.csv", lambda s: s.replace("0.75", "0.76"),
                 "Epoch 50 differs from clean"),
                ("switch60000", "context_eval_metrics.csv", lambda s: s.rsplit("\n", 2)[0], "Incomplete or duplicate grid"),
                ("clean2000", "metrics.csv", lambda s: s.replace("2.25", "nan"), "Invalid value for ce"),
                ("clean2000", "metrics.csv", lambda s: s.replace(",32,train,", ",31,train,"), "updates"),
                ("fgsm50", "fgsm_mnist_raw_results.csv",
                 lambda s: self.changed_fgsm(s, "test_acc", "1.2"), "test_acc"),
                ("fgsm50", "fgsm_mnist_raw_results.csv",
                 lambda s: self.changed_fgsm(s, "test_loss", "-4"), "test_loss"),
                ("fgsm50", "fgsm_mnist_raw_results.csv", lambda s: s.replace("0.75", "0.76"), "epsilon=0"),
            ):
                with self.subTest(stage=stage, file=file):
                    path = root / f"{stage}-seed05.zip"
                    original = path.read_bytes()
                    with ZipFile(BytesIO(original)) as src, ZipFile(path, "w") as dst:
                        for n in src.namelist():
                            raw = src.read(n)
                            dst.writestr(n, change(raw.decode()) if n == f"data/{file}" else raw)
                    code, text = invoke(*args)
                    self.assertEqual(code, 1, text)
                    self.assertIn(error, text)
                    path.write_bytes(original)
            (root / "switch512-seed05.zip").unlink()
            self.assertIn("Missing tasks: switch512-seed05", invoke(*args)[1])

    @staticmethod
    def changed_fgsm(text, column, value):
        lines = text.splitlines()
        names = lines[0].split(",")
        i = next(i for i, line in enumerate(lines) if ",0.02," in line)
        fields = lines[i].split(",")
        fields[names.index(column)] = value
        lines[i] = ",".join(fields)
        return "\n".join(lines)

    def test_completed_manifests_are_reusable(self):
        with TemporaryDirectory() as tmp, synthetic_bundle() as bundle:
            base = Path(tmp).resolve()
            for name, stage in (("mnist-static", "static50"), ("mnist-switching", "switch60000"),
                                ("mnist-fgsm", "fgsm50")):
                attempt = base / stage / "seed-5"
                with ZipFile(BytesIO(bundle.read(f"queue/{stage}-seed05.zip"))) as archive:
                    archive.extractall(attempt)
                if stage == "static50":
                    for run in (attempt / "data/runs").iterdir():
                        (run / "checkpoints").mkdir()
                        (run / "checkpoints/checkpoint_last.pt").write_bytes(b"weights")
                if stage == "fgsm50":
                    static = base / "static50/seed-5/data"
                    (attempt / "data/manifest.json").write_text(json.dumps(dict(
                        seeds=[5], variants=queue.PAIR, trained_dir=str(static),
                        epsilons_raw_pixel_units=[i / 100 for i in range(6)])))
                    evaluation = queue.Evaluation(stage, 5, queue.PAIR, static, attempt)
                    evaluation.finish(evaluation.inputs())
                args = (name, "--output", tmp, "--seeds", "5")
                plan = planned(*args)
                self.assertFalse(plan.blockers, plan.blockers)
                self.assertEqual(plan.tasks, {f"{stage}-seed05": "completed"})
                self.assertFalse(plan.commands)
                self.assertNotIn("separate directory", invoke("report", *args, "--plan")[1])
                if stage == "fgsm50":
                    reuse = planned(*args, "--input", base / "static50/seed-5/data")
                    self.assertFalse(reuse.blockers, reuse.blockers)
                    self.assertFalse(reuse.commands)

    def test_frozen_reuse_requires_original_inputs_and_unchanged_checkpoint(self):
        with TemporaryDirectory() as tmp, synthetic_bundle() as bundle:
            base = Path(tmp).resolve()
            static = base / "static50/seed-5/data"
            attempt = base / "frozen50/seed-5"
            for stage in ("static50", "frozen50"):
                with ZipFile(BytesIO(bundle.read(f"queue/{stage}-seed05.zip"))) as source:
                    source.extractall(base / stage / "seed-5")
            for run in (static / "runs").iterdir():
                (run / "checkpoints").mkdir()
                checkpoint = run / "checkpoints/checkpoint_last.pt"
                checkpoint.write_bytes(b"original")
            args = ("frozen50", "--output", base, "--seeds", "5")
            self.assertTrue(planned(*args, "--input", base / "missing").blockers)
            self.assertTrue(planned(*args).blockers)  # no evidence for a standalone CSV
            evaluation = queue.Evaluation("frozen50", 5, queue.PAIR, static, attempt)
            evaluation.finish(evaluation.inputs())
            self.assertFalse(planned(*args).blockers)
            self.assertFalse(planned(*args).commands)
            (static / "runs/pc_K0__seed5/checkpoints/checkpoint_last.pt").write_bytes(b"changed")
            plan = planned(*args)
            self.assertTrue(plan.blockers)
            self.assertEqual(plan.tasks["frozen50-seed05"], "incomplete")

    def test_mixed_inclusive_seed_order_and_errors(self):
        for values, expected in [
            ("0", [0]), ("5-8", [5, 6, 7, 8]), ("0-2,5,8-10", [0, 1, 2, 5, 8, 9, 10]),
            (["9", "0-2", "5,7", "4-4"], [9, 0, 1, 2, 5, 7, 4]),
            (["5", "6", "7", "8"], [5, 6, 7, 8]),
        ]:
            self.assertEqual(cli.parse_seeds(values), expected)
        for value in ([], "", "-1", "3-2", "2.5", "+1", "5--6", "3,", "5,,6", "a", "5,05", ["1-3", "3"]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                cli.parse_seeds(value)
        code, message = invoke("run", "mnist-ablations", "--seeds", "2-5", "4", "--plan")
        self.assertEqual(code, 2)
        self.assertIn("Duplicate seed: 4", message)

    def test_frozen_export_records_the_original_evaluator_even_in_an_optimized_queue(self):
        with TemporaryDirectory() as tmp, synthetic_bundle() as bundle:
            out = Path(tmp)
            source = out / "source"
            static = source / "static50/seed-5"
            with ZipFile(BytesIO(bundle.read("queue/static50-seed05.zip"))) as archive:
                archive.extractall(static)
            for run in (static / "data/runs").iterdir():
                (run / "checkpoints").mkdir()
                (run / "checkpoints/checkpoint_last.pt").write_bytes(b"weights")
            machine = dict(mnist_worker="optimized", mnist_validation="test", optimized_sha256="test", gpu="GPU")
            (out / "environment.json").write_text(json.dumps(machine))

            def simulate(command, attempt, report):
                self.assertEqual(command[0], TESTING / "training/evaluate_original.py")
                with ZipFile(BytesIO(bundle.read("queue/frozen50-seed05.zip"))) as archive:
                    archive.extractall(attempt)

            jobs = [("static50", 5, None), ("frozen50", 5, None)]
            with patch.object(queue, "plan", return_value=jobs), patch.object(queue, "check_static_state"), \
                    patch.object(queue, "execute", side_effect=simulate), redirect_stdout(StringIO()):
                self.assertEqual(queue.run_tasks(TESTING, out, [5], optimized=True, reuse=source), 0)
            with ZipFile(out / "archives/frozen50-seed05.zip") as archive:
                self.assertEqual(json.loads(archive.read("environment.json")), dict(mnist_worker="original", gpu="GPU"))
            self.assertEqual(json.loads((out / "environment.json").read_text()), machine)
            self.assertIsNotNone(queue.accepted_attempt(out, "frozen50-seed05"))

    def test_queue_defaults_match_the_paper(self):
        for name, flags, total in (("mnist-experiments", [], 175), ("mnist-ablations", ["--ablations"], 300)):
            plan = planned(name)
            self.assertEqual(plan.seeds, tuple(range(25)))
            self.assertEqual(len(plan.tasks), total)
            with patch.object(sys, "argv", ["queue", "--plan", *flags]), redirect_stdout(StringIO()) as log:
                self.assertEqual(queue.main(), 0)
            self.assertIn(f"Total: {total} tasks, seeds {list(plan.seeds)}", log.getvalue())

    def test_queue_identity_counts_order_and_output(self):
        for name, ablations, counts in (
            ("mnist-ablations", True, (24, 240, 216)),
            ("mnist-experiments", False, (14, 140, 126)),
        ):
            for (first, last), count in zip(((5, 6), (5, 24), (7, 24)), counts):
                plan = planned(name, "--seeds", f"{first}-{last}")
                jobs = list(queue.plan(list(range(first, last + 1)), ablations))
                self.assertEqual(len(plan.tasks), count)
                self.assertEqual(list(plan.tasks), [queue.key(*job) for job in jobs])
                self.assertEqual(plan.out, OUTPUT / "ablations" if ablations else OUTPUT)
                command, = plan.commands
                self.assertEqual(command[0], str(Path(queue.__file__)))
                self.assertEqual("--ablations" in command, ablations)
                self.assertEqual(command[command.index("--seeds")+1:], list(map(str, range(first, last+1))))
        self.assertEqual(len(planned("mnist-experiments", "--seeds", "0-24").tasks), 175)
        self.assertEqual(list(planned("mnist-ablations", "--seeds", 5, 6).tasks),
                         list(planned("mnist-ablations", "--seeds", "5-6").tasks))

    def test_variants_fixed_panels_and_custom_labels(self):
        plan = planned("mnist-ablations", "--seeds", "8,5", "--variants", "astro_gain_only")
        self.assertTrue(plan.custom)
        self.assertEqual(list(plan.tasks), [
            f"{stage}-seed{seed:02}-astro_gain_only" for seed in (8, 5)
            for stage in ("static50", "fgsm50", "switch60000")])
        for name, option, value in (
            ("mnist-ablations", "--variants", "full_astro_pc"),
            ("mnist-experiments", "--variants", "pc_K0"),
            ("mnist-static", "--variants", "pc_K0,pc_K0"),
            ("mnist-switching", "--variants", "invalid"),
            ("xor-sweep", "--seeds", "0"), ("xor-sweep", "--seeds", "0,10001"),
            ("depth", "--depths", "5"), ("depth", "--depths", "2,2"),
            ("mnist-passive", "--variants", "pc_K0"),
            ("mnist-replay", "--seeds", "3"), ("mnist-clean", "--workers", "4"),
        ):
            with self.subTest(name=name, value=value):
                self.assertEqual(invoke("run", name, option, value, "--plan")[0], 2)

    def test_read_only_plan_and_invalid_receipt(self):
        with TemporaryDirectory() as tmp, patch.object(subprocess, "run") as run:
            base = Path(tmp).resolve()
            out = base / "ablations"
            args = ("run", "mnist-ablations", "--output", out, "--seeds", "5-6", "--check")
            code, text = invoke(*args, "--plan")
            self.assertEqual(code, 0)
            self.assertIn("Total: 24", text)
            self.assertFalse(out.exists())
            folder = out / "tasks" / queue.key("static50", 5, queue.ABLATIONS[0])
            (folder / "attempt-old").mkdir(parents=True)
            receipt = folder / "completed.json"
            receipt.write_text('{"attempt":"attempt-old"}', encoding="utf-8")
            before = list(out.rglob("*"))
            code, text = invoke(*args, "--plan")
            self.assertIn("Missing local archive", text)
            self.assertIn("Incomplete: 1 | Pending: 23", text)
            self.assertEqual(invoke(*args[:-1])[0], 2)
            self.assertEqual(list(out.rglob("*")), before)
            self.assertFalse((out / "run.lock").exists())
            run.assert_not_called()
            archive = out / "archives" / f"{folder.name}.zip"
            archive.parent.mkdir()
            with ZipFile(archive, "w") as bundle:
                bundle.writestr("environment.json", "{}")
            receipt.write_text('{"attempt":"attempt-noexist"}', encoding="utf-8")
            self.assertIn("Invalid receipt attempt", invoke(*args, "--plan")[1])
            run.assert_not_called()

    def test_resume_alternate_receipt_and_matching_fgsm_only_in_temporary_queue(self):
        with TemporaryDirectory() as tmp, synthetic_bundle(ablations=True) as bundle:
            base = Path(tmp).resolve()
            out = base / "ablations"
            model = "astro_gain_only"
            jobs = list(queue.plan([5], True, [model]))
            (out / "archives").mkdir(parents=True)
            # Some receipts have no archive digest, but the measurements must match.
            for job in (jobs[0], jobs[2]):
                key = queue.key(*job)
                folder = out / "tasks" / key
                attempt = folder / "attempt-original"
                export = out / "archives" / f"{key}.zip"
                export.write_bytes(bundle.read(f"queue/{key}.zip"))
                with ZipFile(export) as archive:
                    archive.extractall(attempt)
                (folder / "completed.json").write_text(json.dumps({"attempt": "attempt-original"}))
            static = out / "tasks" / queue.key(*jobs[0]) / "attempt-original" / "data"
            checkpoint = static / "runs" / f"{model}__seed5" / "checkpoints" / "checkpoint_last.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"original")
            (out / "tasks" / queue.key(*jobs[1]) / "attempt-interrupted").mkdir(parents=True)
            args = ("run", "mnist-ablations", "--out", base, "--seeds", "5", "--variants", model)
            self.assertIn("Completed: 2 | Incomplete: 1 | Pending: 0", invoke(*args, "--plan")[1])

            def simulate(command, attempt, report):
                self.assertEqual(command, queue.command("fgsm50", 5, TESTING, attempt, static, model))
                with ZipFile(BytesIO(bundle.read(f"queue/{queue.key(*jobs[1])}.zip"))) as archive:
                    archive.extractall(attempt)

            def run_launcher(command, **kwargs):
                self.assertEqual(command[2], str(Path(queue.__file__)))
                self.assertEqual(kwargs["cwd"], ROOT)
                with patch.object(sys, "argv", command[2:]):
                    return subprocess.CompletedProcess(command, queue.main())

            with patch.object(cli, "prepare_mnist"), patch.object(subprocess, "run", side_effect=run_launcher), \
                    patch.object(queue, "check_machine", return_value={}), \
                    patch.object(queue, "check_static_state"), \
                    patch.object(queue, "select_implementation", return_value=ORIGINAL), \
                    patch.object(queue, "execute", side_effect=simulate) as worker:
                self.assertEqual(invoke(*args, "--resume")[0], 0)
                self.assertEqual(invoke(*args)[0], 0)
                worker.assert_called_once()
                self.assertEqual(checkpoint.read_bytes(), b"original")
                self.assertIn("Completed: 3", invoke(*args, "--plan")[1])
                checkpoint.write_bytes(b"changed")
                self.assertIn("Unverified fgsm50", invoke(*args, "--plan")[1])

    def test_interrupted_static_and_switching_block_unsafe_resume_before_writing(self):
        with TemporaryDirectory() as tmp, patch.object(subprocess, "run") as worker, \
                patch.object(cli, "prepare_mnist") as prepare:
            for name, stage in (("mnist-static", "static50"), ("mnist-switching", "switch60000")):
                data = Path(tmp, stage, "seed-5", "data")
                run = data / "runs" / "pc_K0__seed5" if stage == "static50" else data / "pc_K0"
                folder = run / "checkpoints" if stage == "static50" else run
                folder.mkdir(parents=True)
                snapshot = run / "config.json"
                snapshot.write_text('{"seed":7}')
                (folder / "checkpoint_last.pt").write_bytes(b"interrupted")
                args = ("run", name, "--seeds", "5", "--output", tmp, "--resume")
                code, output = invoke(*args)
                self.assertEqual(code, 2, output)
                self.assertIn("RNG" if stage == "switch60000" else "seed: expected 5", output)
                self.assertEqual(snapshot.read_text(), '{"seed":7}')
            worker.assert_not_called()
            prepare.assert_not_called()

    def test_m02_measurements_are_not_reusable_weights(self):
        with TemporaryDirectory() as tmp, synthetic_bundle() as bundle:
            base = Path(tmp)
            attempt = base / "clean60000/seed-5"
            with ZipFile(BytesIO(bundle.read("queue/clean60000-seed05.zip"))) as archive:
                archive.extractall(attempt)
            args = ("clean60000", "--seeds", 5, "--output", base)
            self.assertTrue(planned(*args).blockers)
            self.assertFalse(planned(*args, "--report-only").blockers)
            folder = attempt / "data/weights"
            folder.mkdir()
            for model in ("PC", "Astro-PC"):
                (folder / f"{model}-seed5.pt").write_bytes(b"weights")
            queue.Training("clean60000", 5, queue.PAIR, attempt).finish()
            self.assertFalse(planned(*args).blockers)
            (folder / "PC-seed5.pt").write_bytes(b"other weights")
            self.assertTrue(planned(*args).blockers)

    def test_standalone_mnist_reuses_exact_reference_commands(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            for stage, name in (("clean2000", "clean2000"), ("clean60000", "clean60000"),
                                ("static50", "mnist-static"), ("fgsm50", "mnist-fgsm"),
                                ("switch512", "mnist-switching-small"), ("switch60000", "mnist-switching"),
                                ("frozen50", "frozen50")):
                args = (stage, 0, TESTING, base / stage / "seed-0", base / "static50" / "seed-0" / "data")
                plan = planned(name, "--seeds", "0", "--output", tmp, "--original")
                self.assertEqual(plan.commands, [list(map(str, queue.command(*args)))])
                plan = planned(name, "--seeds", "0", "--output", tmp)
                self.assertEqual(plan.commands, [list(map(str, queue.command(*args, optimized=True)))])
            plan = planned("mnist-static", "--seeds", "0-4", "--variants", "pc_K0,full_astro_pc",
                           "--workers", "0", "--output", tmp)
            self.assertEqual(len(plan.commands), 5)
            self.assertEqual(Path(plan.commands[0][0]), queue.WORKER)
            self.assertEqual(Path(plan.commands[0][1]).parent, VENDOR)
            self.assertIn("pc_K0,full_astro_pc", plan.commands[0])
            self.assertFalse(list(base.iterdir()))

    def test_optimized_default_and_original_share_outputs(self):
        with TemporaryDirectory() as tmp:
            for name in ("mnist-clean", "mnist-static", "mnist-switching", "mnist-switching-small", "mnist-fgsm"):
                args = (name, "--seeds", 5, "--output", tmp)
                default, original = planned(*args), planned(*args, "--original")
                # One output tree: both implementations produce the same results and receipts.
                self.assertEqual(default.out, original.out)
                self.assertEqual(default.commands, [[str(queue.WORKER), *cmd] for cmd in original.commands])
            for name in ("mnist-experiments", "mnist-ablations"):
                args = (name, "--seeds", 5, "--output", tmp)
                self.assertNotIn("--original", planned(*args).commands[0])
                self.assertIn("--original", planned(*args, "--original").commands[0])
                self.assertEqual(planned(*args).tasks, planned(*args, "--original").tasks)
            self.assertEqual(planned("mnist-ablations").out, OUTPUT / "ablations")
            for stage, seed, model in queue.plan([5], True):
                args = (stage, seed, TESTING, Path(tmp), Path(tmp), model)
                self.assertEqual(queue.command(*args, optimized=True), [queue.WORKER, *queue.command(*args)])
            frozen = ("frozen50", 5, TESTING, Path(tmp), Path(tmp))
            self.assertEqual(queue.command(*frozen, optimized=True), queue.command(*frozen))
            self.assertEqual(invoke("run", "xor", "--original", "--plan")[0], 2)
            self.assertEqual(invoke("report", "mnist-static", "--original", "--plan")[0], 2)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_previous_queue_format_is_never_overwritten(self):
        for marker in ("fila.lock", "tarefas"):
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                if marker == "tarefas":
                    (root / marker).mkdir()
                else:
                    (root / marker).touch()
                with self.assertRaisesRegex(ValueError, "older queue format"), queue.run_lock(root):
                    self.fail("An old queue must not be modified")
                self.assertEqual(list(root.iterdir()), [root / marker])

    def test_standalone_dispatch_resolves_the_implementation_once(self):
        with TemporaryDirectory() as tmp, patch.object(cli, "prepare_mnist"), \
                patch.object(subprocess, "run") as run, redirect_stdout(StringIO()) as output:
            run.return_value.returncode = 0
            args = ("run", "clean2000", "--seeds", "0", "--output", tmp)
            reference = list(map(str, queue.command("clean2000", 0, TESTING,
                                                    Path(tmp).resolve() / "clean2000" / "seed-0", None)))
            for resolution, expected in ((ORIGINAL, reference), (dict(implementation="optimized", reason="receipt"),
                                                                 [str(queue.WORKER), *reference])):
                with patch.object(cli, "mnist_implementation", return_value=resolution) as resolve:
                    self.assertEqual(cli.main(list(args)), 0)
                    resolve.assert_called_once()
                self.assertEqual(run.call_args.args[0][2:], expected)
                self.assertIn(f"MNIST implementation: {resolution['implementation']}", output.getvalue())
            with patch.object(cli, "mnist_implementation") as resolve:
                self.assertEqual(cli.main([*args, "--original"]), 0)
                resolve.assert_not_called()
            self.assertEqual(run.call_args.args[0][2:], reference)
            marker = Path(tmp) / "report/clean2000/reconstruction.json"
            self.assertTrue(json.loads(marker.read_text())["partial"])

    def test_validate_command_translation(self):
        def translated(*argv):
            return cli.validation_command(cli.parser().parse_args(["validate", *map(str, argv)]))

        module = ["-B", "-m", "reproduction.experiments.validation"]
        self.assertEqual(translated(), [*module, "run"])
        self.assertEqual(translated("--status"), [*module, "status"])
        self.assertEqual(translated("--full", "--keep"), [*module, "run", "--full", "--keep"])
        queue_dir = Path("q").resolve()
        self.assertEqual(translated("--replay", "q", "--seeds", "5-6", "--stages", "static50"),
                         [*module, "replay", "--queue", str(queue_dir), "--seeds", "5,6", "--stages", "static50"])
        for argv in (("--status", "--quick"), ("--quick", "--full"), ("--seeds", "5"), ("--replay", "q", "--full")):
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                translated(*argv)
        with patch.object(subprocess, "run") as run:
            self.assertEqual(invoke("validate", "--status", "--keep")[0], 2)
            run.assert_not_called()

    def test_verbose_mnist_implementation_and_effective_selection(self):
        for name, script in (("mnist-static", "exp_static_corruptions.py"), ("mnist-fgsm", "exp_fgsm.py"),
                             ("mnist-switching", "switch_protocol.py")):
            plan = planned(name, "--seeds", "5", "--variants", "all")
            parent = queue.EXPERIMENTS_DIR if name == "mnist-switching" else VENDOR
            self.assertEqual([Path(p) for p in plan.commands[0][:2]], [queue.WORKER, parent / script])
            code, output = invoke("run", name, "--seeds", "5", "--variants", "all", "--plan", "--verbose")
            self.assertEqual(code, 0)
            self.assertIn("Active state coupling is 0.5", output)
            self.assertIn("Execution: the launcher selects the optimized implementation", output)
            self.assertIn("drift logging=off", output)
            self.assertIn("pc_K0: K=0 coupling=off", output)
            self.assertIn("pc_memory_K2: K=2 coupling=off", output)
            self.assertIn("passive_astro_pc: K=2 coupling=0.5", output)
            if name == "mnist-fgsm":
                self.assertIn("epsilon=0,0.01,0.02,0.03,0.04,0.05", output)
        self.assertEqual(planned("mnist-static").models, queue.PAIR)
        self.assertEqual(planned("mnist-static").seeds, tuple(range(25)))
        for name, script in (("clean2000", "training/run_mnist.py"), ("clean60000", "training/run_mnist.py")):
            self.assertEqual(Path(planned(name, "--seeds", "5").commands[0][1]), TESTING / script)
        frozen = planned("frozen50", "--seeds", "5")
        self.assertEqual(Path(frozen.commands[0][0]), TESTING / "training/evaluate_original.py")
        self.assertIn("Execution: original scripts from 2db791e.", frozen.notes)
        panel = planned("mnist-switching-small", "--seeds", "5").commands[0]
        self.assertEqual(Path(panel[1]), queue.EXPERIMENTS_DIR / "extend_context_512.py")
        self.assertEqual(Path(panel[panel.index("--testing") + 1]), TESTING)

    def test_reject_fgsm_from_another_training_directory(self):
        with TemporaryDirectory() as tmp, patch.object(subprocess, "run") as run:
            base = Path(tmp).resolve()
            folder = base / "fgsm50" / "seed-0" / "data"
            folder.mkdir(parents=True)
            (folder / "manifest.json").write_text(json.dumps({
                "trained_dir": str(base / "first"), "seeds": [0], "variants": ["pc_K0"],
                "epsilons_raw_pixel_units": [i / 100 for i in range(6)]}))
            (folder / "fgsm_mnist_raw_results.csv").write_text(
                "seed,model_name,epsilon,test_acc,test_loss\n" +
                "".join(f"0,pc_K0,{i / 100},0.95,0.1\n" for i in range(6)))
            code, text = invoke("run", "mnist-fgsm", "--seeds", "0", "--variants", "pc_K0",
                                "--output", tmp, "--input", base / "other")
            self.assertEqual(code, 2)
            self.assertIn("different training source", text)
            self.assertNotIn("separate directory", text)
            reuse = planned("mnist-fgsm", "--seeds", "0", "--variants", "pc_K0",
                            "--output", tmp, "--input", base / "first")
            self.assertTrue(any("Unverified fgsm50" in error for error in reuse.blockers))
            self.assertFalse(reuse.commands)
            run.assert_not_called()

    def test_reject_reuse_of_different_clean_subset_before_download(self):
        with TemporaryDirectory() as tmp, patch.object(cli, "prepare_mnist") as fetch, \
                patch.object(subprocess, "run") as run:
            data = Path(tmp) / "clean2000" / "seed-0" / "data"
            data.mkdir(parents=True)
            source = TESTING / "training/results/protocol.json"
            protocol = json.loads(source.read_text(encoding="utf-8"))
            protocol.update(seeds=[0], subset_seed=99)
            (data / "protocol.json").write_text(json.dumps(protocol))
            code, text = invoke("run", "clean2000", "--seeds", "0", "--output", tmp)
            self.assertEqual(code, 2)
            self.assertIn("Incompatible clean2000 subset_seed", text)
            fetch.assert_not_called()
            run.assert_not_called()

    def test_paper_report_rejects_partial_cohorts_and_never_starts_workers(self):
        with TemporaryDirectory() as tmp, patch.object(subprocess, "run") as run:
            table = Path(tmp) / "table10.csv"
            table.write_text("series,n,metric,comparator\npaper,5,clean_accuracy_pp,PC\n"
                             "aligned,25,clean_accuracy_pp,PC\n")
            plan = planned("paper", "--report-only", "--input", table)
            self.assertFalse(plan.experiment.members)
            self.assertTrue(plan.blockers)
            self.assertEqual(plan.experiment.dependencies, str(table.resolve()))
            code, text = invoke("report", "paper", "--input", table)
            self.assertEqual(code, 2)
            self.assertIn("Expected a local run directory", text)
            run.assert_not_called()

    def test_reports_and_group_preflight_never_dispatch_training(self):
        with TemporaryDirectory() as tmp, patch.object(subprocess, "run") as run, \
                patch.object(cli, "find_spec", return_value=None), patch.object(cli, "prepare_mnist") as prepare:
            code, text = invoke("run", "drift")
            self.assertEqual(code, 2)
            self.assertIn("python -m astropc list", text)
            code, text = invoke("run", "paper", "--output", tmp)
            self.assertEqual(code, 2)
            self.assertIn("Blocker:", text)
            self.assertEqual(invoke("status", "mnist-experiments", "--output", tmp)[0], 0)
            self.assertEqual(invoke("report", "mnist-experiments", "--plan", "--output", tmp)[0], 0)
            plan = invoke("report", "paper", "--plan")[1]
            self.assertIn("Rebuild from supplied measurements", plan)
            self.assertIn("Table S9 and the two-sided exact McNemar test", plan)
            run.assert_not_called()
            prepare.assert_not_called()
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_companions_require_bundled_sources(self):
        with TemporaryDirectory() as tmp, patch.object(subprocess, "run") as run:
            out = Path(tmp) / "new"
            for name in ("xor-sweep", "mnist-replay"):
                plan = planned(name, "--output", out)
                self.assertEqual(plan.blockers, [])
                command = plan.commands[0]
                if name == "xor-sweep":
                    self.assertEqual(Path(command[command.index("--components") + 1]), TESTING / "components")
                    self.assertEqual(command[command.index("--seeds") + 1:], list(map(str, range(25))))
                else:
                    self.assertTrue(Path(command[0]).is_relative_to(TESTING))
                with patch.object(cli.runners, "TESTING", Path(tmp) / "absent"):
                    self.assertEqual(invoke("run", name, "--output", out)[0], 2)
            run.assert_not_called()
            self.assertFalse(out.exists())

    def test_xor_sweep_rejects_mismatched_selection(self):
        with TemporaryDirectory() as tmp, patch.object(subprocess, "run", side_effect=AssertionError("worker")):
            folder = Path(tmp) / "sweep_results"
            folder.mkdir()
            (folder / "protocol.json").write_text(json.dumps({"seeds": list(range(12))}))
            for name in ("seed_metrics.csv", "gradient_drift.csv.gz", "mismatch_ticks.csv.gz"):
                (folder / name).touch()
            args = ("xor-sweep", "--output", Path(tmp) / "sweep_results")
            for action in ("run", "report"):
                self.assertEqual(invoke(action, *args)[0], 2)
            original = planned(*args, "--seeds", "0-11")
            self.assertFalse(original.blockers)
            self.assertIn("--report-only", original.commands[0])

    def test_paper_checks_figure_dependency_before_training(self):
        with TemporaryDirectory() as tmp, patch.object(cli, "find_spec", side_effect=lambda name: (
                None if name == "reportlab" else True)):
            plan = planned("paper", "--output", tmp)
            self.assertIn("Missing Python package: reportlab", plan.blockers)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_group_dependencies_and_separate_destinations(self):
        with TemporaryDirectory(prefix="paper output ") as tmp:
            out = Path(tmp).resolve()
            plan = planned("paper", "--output", out)
            members = plan.experiment.members
            self.assertEqual(len(members), len(set(members)))
            self.assertEqual(len(plan.commands), len({tuple(cmd) for cmd in plan.commands}))
            # The main queue and individual stage commands cover the same tasks.
            main = []
            for path in plan.tasks:
                member, key = path.split("/", 1)
                if member == "mnist-experiments" or member in cli.STAGES and member != "mnist-passive":
                    main.append(key)
            self.assertCountEqual(main, [queue.key(*job) for job in queue.plan(range(25))])
            for child in ("mnist-fgsm", "frozen50", "confidence", "curvature"):
                self.assertFalse(any(b.startswith(child + ":") for b in plan.blockers), child)
            for name, size in (("mnist-ablations", 300), ("mnist-passive", 10), ("depth", 200), ("mnist-step-size", 4),
                               ("xor-smoothing", 1), ("mnist-switching-small", 25)):
                self.assertEqual(plan.experiment.members.count(name), 1)
                self.assertEqual(sum(k.startswith(name + "/") for k in plan.tasks), size)
            commands = [Path(c[1] if Path(c[0]) == queue.WORKER else c[0]).name for c in plan.commands]
            self.assertLess(commands.index("exp_static_corruptions.py"), commands.index("exp_fgsm.py"))
            self.assertEqual(commands.count("run_all.py"), 1)
            self.assertNotIn("fgsm_replay.py", commands)
            for subdir in ("xor", "xor-sweep", "mnist-replay", "xor-smoothing", "mnist-step-size"):
                self.assertTrue(any(str(out / subdir) in cmd for cmd in plan.commands), subdir)
            self.assertEqual(list(out.iterdir()), [])

    def test_step_size_runs_pilot_then_paired_models_and_follows_up_at_original_rate(self):
        with TemporaryDirectory() as tmp, patch.object(cli, "find_spec", return_value=True), \
                patch.object(cli, "prepare_mnist") as prepare, patch.object(subprocess, "run") as worker:
            out = Path(tmp).resolve() / "study"
            args = ("mnist-step-size", "--output", out, "--workers", "2")
            for action in ("run", "status"):
                code, text = invoke(action, *args, "--plan", "--verbose")
                self.assertEqual(code, 0, text)
                self.assertIn("64 PC pilots", text)
            for flags in (("--seeds", "1"), ("--variants", "all"), ("--workers", "0"), ("--resume",)):
                self.assertEqual(invoke("run", *args, *flags)[0], 2)
            prepare.assert_not_called()
            worker.assert_not_called()
            self.assertFalse(out.exists())
            worker.return_value.returncode = 0
            self.assertEqual(invoke("run", *args)[0], 0)
            prepare.assert_called_once_with(cli.RAW)
            commands = [call.args[0][2:] for call in worker.call_args_list]
            self.assertEqual([Path(c[0]).name for c in commands],
                             ["tune.py", "run.py", "extend_low_rate.py", "report.py"])
            for command, folder in zip(commands, ("base", "base", "followup")):
                self.assertEqual(command[command.index("--workers") + 1], "2")
                self.assertEqual(command[command.index("--output") + 1], str(out / folder))
            self.assertEqual(commands[2][commands[2].index("--base") + 1], str(out / "base"))
            self.assertEqual(commands[3][1:], ["--input", str(out), "--output", str(out), "--in-place"])
            worker.reset_mock()
            worker.return_value.returncode = 1
            self.assertEqual(invoke("run", *args)[0], 1)
            worker.assert_called_once()
            worker.reset_mock()
            (out / "base").mkdir()
            self.assertEqual(invoke("run", *args)[0], 2)
            self.assertEqual(invoke("report", "mnist-step-size", "--input", out)[0], 2)
            worker.assert_not_called()

    def test_paper_rejects_concurrent_launches_and_releases_the_directory_on_failure(self):
        with TemporaryDirectory() as tmp, patch.object(cli, "find_spec", return_value=True), \
                patch.object(cli.runners, "os") as system, patch.object(queue, "check_machine"), \
                patch.object(cli, "prepare_mnist", side_effect=AssertionError("download")):
            system.name = "posix"
            out = Path(tmp) / "study"
            args = ("run", "paper", "--output", out)

            def during_first_training(command, **kwargs):
                with patch.object(subprocess, "run", side_effect=AssertionError("duplicate training")):
                    for name, folder in (("paper", out), ("mnist-switching", out), ("xor", out / "xor")):
                        code, text = invoke("run", name, "--output", folder)
                        self.assertEqual(code, 2, text)
                        self.assertIn("already using", text)
                    self.assertEqual(invoke(*args, "--plan")[0], 0)
                    self.assertEqual(invoke("status", "paper", "--output", out)[0], 0)
                return subprocess.CompletedProcess(command, 1)

            with patch.object(subprocess, "run", side_effect=during_first_training) as worker:
                self.assertEqual(invoke(*args)[0], 1)
                worker.assert_called_once()
            with queue.run_lock(out), queue.run_lock(out / "xor"):
                self.assertFalse(queue.has_outputs(out / "xor"))

    def test_xor_sweep_accepts_a_released_lock_but_never_overwrites_partial_data(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = ("xor-sweep", "--output", out)
            with queue.run_lock(out), patch.object(subprocess, "run", side_effect=AssertionError("worker")):
                self.assertIn("already using", invoke("run", *args)[1])
            self.assertFalse(planned(*args).blockers)
            (out / "partial.csv").touch()
            self.assertTrue(planned(*args).blockers)

    def test_group_checks_cuda_before_starting_any_member_but_not_during_planning(self):
        with TemporaryDirectory() as tmp, patch.object(cli, "find_spec", return_value=True), \
                patch.object(cli.runners, "os") as system, patch.object(cli, "prepare_mnist") as prepare, \
                patch.object(queue, "check_machine", side_effect=RuntimeError("CUDA is unavailable")) as check, \
                patch.object(subprocess, "run", side_effect=AssertionError("worker")):
            system.name = "posix"
            args = ("run", "paper", "--output", tmp)
            self.assertNotIn("Blocker:", invoke(*args, "--plan")[1])
            check.assert_not_called()
            code, text = invoke(*args)
            self.assertEqual(code, 2, text)
            self.assertIn("CUDA is unavailable", text)
            prepare.assert_not_called()
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_paper_catalogue_and_supplementary_figures(self):
        names = {line.split()[0] for line in invoke("list")[1].splitlines()}
        self.assertEqual(names, set(REGISTRY))
        self.assertEqual(names, set(REGISTRY["paper"].members) | {
            "paper", "mnist-clean", "mnist-experiments", "matched25", "returns", "mnist-curves",
            "replay-traces", "replay-fgsm"})
        self.assertIn("Figure S2", invoke("list", "mnist-curves")[1])
        self.assertIn("Table S2", invoke("list", "returns")[1])
        self.assertIn("25", invoke("run", "mnist-static", "--plan")[1])
        self.assertIn("1 for testing", invoke("run", "xor", "--seed", 0, "--plan")[1])
        self.assertEqual(invoke("run", "xor", "--seed", 1, "--plan")[0], 2)
        self.assertIn("1050 fits", invoke("run", "xor-sweep", "--plan")[1])

    def test_switching_default_and_all_variants_match_documented_counts(self):
        with TemporaryDirectory() as tmp:
            for flags, n in (((), 75), (("--variants", "all"), 175)):
                plan = planned("mnist-switching", "--seeds", "0-24", "--output", tmp, *flags)
                self.assertEqual(plan.seeds, tuple(range(25)))
                self.assertEqual(len(plan.commands) * len(plan.models), n)
                self.assertEqual(set(plan.models), set(queue.THREE) | (set(queue.ABLATIONS) if flags else set()))
                for command in plan.commands:
                    self.assertEqual(command[command.index("--variants") + 1], ",".join(plan.models))

    def test_one_seed_keeps_the_complete_schedule_with_either_engine(self):
        for name in ("mnist-switching", "mnist-switching-small"):
            original = planned(name, "--original", "--seeds", "0")
            default = planned(name, "--seeds", "0")
            self.assertEqual(default.commands[0][1:], original.commands[0])
            self.assertTrue(any("active coupling 0.5" in note for note in original.notes))
            if name == "mnist-switching":
                cmd = original.commands[0]
                for arg, value in (("--context_sequence", ",".join(queue.CONTEXTS)),
                                   ("--cycles", "3"), ("--block_epochs", "2")):
                    self.assertEqual(cmd[cmd.index(arg) + 1], value)
        from reproduction.experiments.switch_protocol import small_protocol
        small = small_protocol()
        self.assertEqual(small["coupling"], .5)
        self.assertEqual(small["schedule"], list(queue.CONTEXTS) * 3)
        self.assertEqual(small["epochs_per_block"], 2)

    def test_audit_defaults_follow_each_queue(self):
        for name in ("mnist-ablations", "mnist-experiments"):
            with patch("astropc.audit.Audit") as audit:
                audit.return_value.report.return_value = 0
                self.assertEqual(invoke("audit", name)[0], 0)
                self.assertEqual(audit.return_value.cohort.call_args.args[1], list(range(25)))
                self.assertEqual(invoke("audit", name, "--seeds", "0-2,7")[0], 0)
                self.assertEqual(audit.return_value.cohort.call_args.args[1], [0, 1, 2, 7])

    def test_depth_uses_the_local_study_or_the_supplied_sheet(self):
        with TemporaryDirectory() as tmp, patch.object(subprocess, "run") as run:
            plan = planned("depth", "--output", tmp)
            self.assertEqual((plan.seeds, plan.models), (tuple(range(25)), queue.PAIR))
            self.assertEqual(len(plan.commands), 200)
            self.assertEqual(plan.seed_label, "0–24")
            subset = planned("depth", "--seeds", "0-2,7", "--output", tmp)
            self.assertEqual(subset.seed_label, "0, 1, 2, 7")
            self.assertEqual(len(subset.commands), 32)
            self.assertEqual(len(planned("depth", "--seeds", "5-8", "--output", tmp).commands), 32)
            self.assertFalse(plan.blockers, plan.blockers)
            self.assertIn("MNIST depth scaling", invoke("list", "depth")[1])
            selected = planned("depth", "--depths", "2,6", "--seeds", 7, "--variants", "pc_K0",
                               "--device", "cpu", "--workers", "0", "--output", tmp)
            self.assertEqual(len(selected.commands), 2)
            self.assertTrue(selected.custom)
            self.assertTrue(planned("depth", "--report-only", "--output", tmp).blockers)
            for action in ("run", "report"):
                code, text = invoke(action, "depth", "--input", tmp, "--output", Path(tmp) / "new")
                self.assertEqual(code, 2)
                self.assertIn("does not accept --input", text)
            self.assertFalse(list(Path(tmp).iterdir()))
            source = Path(tmp) / "sheet.zip"
            source.touch()  # Planning checks existence. The report verifies the contents.
            sheet = planned("depth", "--report-only", "--measurements", source, "--output", Path(tmp) / "report")
            self.assertFalse(sheet.blockers)
            self.assertEqual(sheet.commands[0][:3], ["-m", "astropc.analysis.paper", "depth"])
            run.assert_not_called()

    def test_controls_offer_matched_subsets(self):
        for name in ("confidence", "pruning-control", "curvature", "mnist-replay", "mnist-passive"):
            with self.subTest(name=name):
                plan = planned(name, "--seeds", "1,3")
                self.assertEqual(plan.seeds, (1, 3))
                if name in ("confidence", "pruning-control", "mnist-replay"):
                    command = plan.commands[0]
                    self.assertIn("reproduction.experiments.controls", command)
                    self.assertIn("--seeds", command)
                self.assertEqual(invoke("run", name, "--seeds", "1,5", "--plan")[0], 2)

    def test_passive_is_an_isolated_static_and_fgsm_pair_per_seed(self):
        with TemporaryDirectory() as tmp, patch.object(subprocess, "run") as worker:
            plan = planned("mnist-passive", "--output", tmp)
            self.assertEqual(plan.out, Path(tmp).resolve() / "mnist-passive")
            self.assertEqual(len(plan.commands), 10)
            self.assertEqual(len(planned("mnist-passive", "--seeds", "0-1", "--output", tmp).commands), 4)
            self.assertEqual(list(plan.tasks), [queue.key(stage, seed) for seed in range(5)
                                                for stage in ("static50", "fgsm50")])
            self.assertFalse(plan.blockers)
            for i in range(0, len(plan.commands), 2):
                fit, fgsm = plan.commands[i:i+2]
                self.assertEqual(fit[fit.index("--variants") + 1], "passive_astro_pc")
                self.assertEqual(fgsm[fgsm.index("--trained_dir") + 1], fit[fit.index("--out_dir") + 1])
            self.assertFalse(list(Path(tmp).iterdir()))
            worker.assert_not_called()

    def test_standalone_and_queue_share_completed_scientific_tasks(self):
        with TemporaryDirectory() as tmp, synthetic_bundle() as bundle:
            base = Path(tmp).resolve()
            source, out = base / "individual", base / "queue"
            with ZipFile(BytesIO(bundle.read("queue/clean2000-seed05.zip"))) as task:
                task.extractall(source / "clean2000/seed-5")
            args = ("mnist-experiments", "--seeds", "5", "--input", source, "--output", out)
            self.assertEqual(planned(*args).tasks["clean2000-seed05"], "completed")
            self.assertFalse(out.exists())
            out.mkdir()
            (out / "environment.json").write_text("{}")
            with patch.object(queue, "plan", return_value=[("clean2000", 5, None)]), \
                    patch.object(queue, "execute") as worker, redirect_stdout(StringIO()):
                self.assertEqual(queue.run_tasks(TESTING, out, [5], reuse=source), 0)
                worker.assert_not_called()
            individual = planned("clean2000", "--seeds", 5, "--input", out, "--output", base / "other")
            self.assertFalse(individual.commands)
            self.assertFalse(individual.blockers)
            self.assertEqual(individual.tasks["clean2000-seed05"], "completed")
            code, text = invoke("report", "clean2000", "--seeds", "5", "--output", source)
            self.assertEqual(code, 0, text)
            report = source / "report/clean2000"
            self.assertTrue((report / "per_seed.csv").is_file())
            data = json.loads((report / "reconstruction.json").read_text())
            self.assertEqual(data["completed_seeds"], {"clean2000": [5]})
            self.assertTrue(data["partial"])
            self.assertFalse((report / "contrasts.csv").exists())

    def test_ablations_import_pairs_and_distinguish_measurements_from_weights(self):
        with TemporaryDirectory() as tmp, synthetic_bundle(ablations=True) as bundle:
            base = Path(tmp).resolve()
            source, out = base / "individual", base / "queue/ablations"
            for stage, seed, model in queue.plan([5], ablations=True):
                assert model is not None
                attempt = source / model / stage / "seed-5"
                static = source / model / "static50/seed-5/data"
                with ZipFile(BytesIO(bundle.read(f"queue/{queue.key(stage, seed, model)}.zip"))) as job:
                    job.extractall(attempt)
                if stage == "static50":
                    checkpoint = static / "runs" / f"{model}__seed5/checkpoints/checkpoint_last.pt"
                    checkpoint.parent.mkdir()
                    checkpoint.write_bytes(b"test checkpoint")
                    queue.Training(stage, seed, (model,), attempt).finish()
                if stage == "fgsm50":
                    (attempt / "data/manifest.json").write_text(json.dumps(dict(
                        seeds=[seed], variants=[model], trained_dir=str(static),
                        epsilons_raw_pixel_units=[i / 100 for i in range(6)])))
                    evaluation = queue.Evaluation(stage, seed, (model,), static, attempt)
                    evaluation.finish(evaluation.inputs())
            plan = planned("mnist-ablations", "--seeds", 5, "--input", source, "--output", out)
            self.assertFalse(plan.blockers)
            self.assertEqual(list(plan.tasks.values()).count("completed"), 12)
            self.assertFalse(out.exists())
            out.mkdir(parents=True)
            with patch.object(queue, "execute", side_effect=AssertionError("worker")), redirect_stdout(StringIO()):
                self.assertEqual(queue.run_tasks(TESTING, out, [5], ablations=True, reuse=source), 0)
            code, text = invoke("audit", "mnist-ablations", "--seeds", 5, "--results", out)
            self.assertEqual(code, 0, text)
            self.assertIn("local receipts verified: 12", text)
            model = queue.ABLATIONS[0]
            args = ("--seeds", 5, "--variants", model, "--input", out.parent, "--output", base / "other")
            reused = planned("mnist-fgsm", *args)
            self.assertFalse(reused.commands or reused.blockers)
            fit = queue.accepted_attempt(out, queue.key("static50", 5, model))
            assert fit is not None
            (fit / "data/runs" / f"{model}__seed5/checkpoints/checkpoint_last.pt").unlink()
            self.assertFalse(planned("mnist-static", *args, "--report-only").blockers)
            self.assertTrue(planned("mnist-static", *args).blockers)
            self.assertTrue(planned("mnist-fgsm", *args).blockers)

    def test_bundled_components_and_read_only_catalogue(self):
        with TemporaryDirectory() as tmp, patch.object(subprocess, "run") as run:
            components = TESTING / "components"
            plan = planned("xor-sweep", "--workers", "3", "--output", Path(tmp) / "fresh")
            self.assertFalse(plan.blockers)
            command, = plan.commands
            self.assertEqual(command[:2], ["-m", "reproduction.experiments.xor_sweep"])
            self.assertEqual(command[command.index("--components") + 1], str(components))
            self.assertEqual(command[command.index("--workers") + 1], "3")
            self.assertEqual(invoke("run", "xor-sweep", "--output", components / "bad")[0], 2)
            for name in REGISTRY:
                code, text = invoke("run", name, "--output", Path(tmp) / "missing", "--plan")
                self.assertEqual(code, 0, name)
                self.assertIn("Pending:", text)
            run.assert_not_called()
            self.assertFalse((Path(tmp) / "missing").exists())
