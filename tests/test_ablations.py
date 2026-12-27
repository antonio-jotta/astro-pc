"""Offline reconstruction of the cumulative MNIST panel and its paired tests."""

from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from panel_fixtures import bundle as synthetic_bundle

from astropc import cli
from astropc.analysis import paper
from reproduction.paper import ablations as abl


def synthetic_passive(root, bundle, seed):
    """Create a synthetic pair of passive training and evaluation tasks."""
    name = f"{abl.PASSIVE}__seed{seed}"
    static = root / "static50" / f"seed-{seed}"
    fgsm = root / "fgsm50" / f"seed-{seed}"
    run = static / "data/runs" / name
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints/checkpoint_last.pt").write_bytes(b"test only")
    (fgsm / "data").mkdir(parents=True)
    for stage, attempt in (("static50", static), ("fgsm50", fgsm)):
        with ZipFile(BytesIO(bundle.read(f"queue/{stage}-seed{seed:02}.zip"))) as source:
            for member in source.namelist():
                if abl.PC in member:
                    continue
                path = attempt / member.replace(abl.ASTRO, abl.PASSIVE)
                text = source.read(member).decode()
                if path.name == "manifest.json":
                    text = json.dumps(dict(json.loads(text), variants=[abl.PASSIVE]))
                elif path.name.endswith("_raw_results.csv"):
                    text = "\n".join(line for line in text.splitlines() if abl.PC not in line)
                else:
                    text = text.replace("astro_state", "passive_slow_gain")
                path.write_text(text.replace(abl.ASTRO, abl.PASSIVE), encoding="utf-8")
    (fgsm / "data/manifest.json").write_text(json.dumps(dict(
        seeds=[seed], variants=[abl.PASSIVE], trained_dir=str(static / "data"),
        epsilons_raw_pixel_units=[i / 100 for i in range(6)])))
    paper.queue.Training("static50", seed, (abl.PASSIVE,), static).finish()
    evaluation = paper.queue.Evaluation("fgsm50", seed, (abl.PASSIVE,), static / "data", fgsm)
    evaluation.finish(evaluation.inputs())


class AblationTests(unittest.TestCase):
    def test_passive_plan_skips_verified_pairs_and_checks_their_inputs(self):
        with TemporaryDirectory() as tmp, synthetic_bundle() as bundle:
            root = Path(tmp).resolve() / "mnist-passive"
            synthetic_passive(root, bundle, 5)
            args = cli.parser().parse_args(["run", "mnist-passive",
                                            "--output", str(root.parent), "--plan"])
            args.report = False
            def check_pair():
                plan = cli.Plan(cli.REGISTRY[args.experiment], root, (5, 6), (abl.PASSIVE,))
                cli.experiments.standalone(plan, args)
                return plan

            plan = check_pair()
            self.assertFalse(plan.blockers, plan.blockers)
            self.assertEqual(len(plan.commands), 2)
            self.assertEqual(set(plan.trainings), {0})
            self.assertEqual(set(plan.evaluations), {1})
            self.assertEqual(plan.evaluations[1].seed, 6)
            (root / "fgsm50/seed-5/evaluation.json").write_text("{}")
            self.assertTrue(check_pair().blockers)

    @staticmethod
    def panel():
        from reproduction.paper import matched

        obs = abl.Observations()
        obs.metrics["switch60000"] = matched.JOINT[3:]
        for _, models, metrics in abl.PANELS:
            for i, model in enumerate(models):
                for seed in range(25):
                    for metric in (*metrics, "final_worst_accuracy_pp"):
                        obs.values[seed, model, metric] = 50 + i * (seed % 3) / 100
        return obs

    def test_complete_table_11_has_sample_sd_and_all_three_panels(self):
        rows = self.panel().table11()
        self.assertEqual(len(rows), 121)
        self.assertEqual({row["panel"] for row in rows}, set("ABC"))
        self.assertTrue(all(r["n"] == 25 and r["sample_sd"] >= 0 for r in rows))
        self.assertEqual({r["model"] for r in rows if r["panel"] == "C"}, set(abl.SEVEN))
        self.assertNotIn(abl.PASSIVE, {r["model"] for r in rows if r["panel"] != "C"})

    def test_all_thirty_signed_comparisons_and_adjustments(self):
        from reproduction.paper import matched

        rows = abl.contrasts(self.panel())
        self.assertEqual(len(rows), 30)
        self.assertEqual({r["metric"] for r in rows}, set(matched.JOINT))
        for field in ("p_t", "p_flip"):
            ordered = sorted(rows, key=lambda row: row[field])
            running = 0
            for i, row in enumerate(ordered):
                running = min(1, max(running, (30-i)*row[field]))
                self.assertEqual(row[field + "_holm"], running)
        self.assertAlmostEqual(rows[0]["p_flip"], 2 / 2**16)

    def test_no_missing_seeds_or_duplicate_comparisons(self):
        panel = self.panel()
        item = dict(metric="clean_accuracy_pp", treatment=abl.ASTRO, comparator=abl.PC)
        with self.assertRaises(ValueError):
            abl.contrasts(panel, [item, item])
        del panel.values[1, abl.PC, "clean_accuracy_pp"]
        with self.assertRaisesRegex(ValueError, "Missing"):
            panel.table11()
        with self.assertRaisesRegex(ValueError, "Missing"):
            abl.contrasts(panel)

    def test_no_passive_imputation_in_table_ten(self):
        from reproduction.paper import matched

        results = {}
        for k in matched.JOINT:
            stage = "fgsm50" if k.startswith("fgsm") else "static50" if k in matched.JOINT[:3] else "switch60000"
            for m in (matched.PC, matched.PAS):
                results[stage, k, m, 25] = dict(metric=k, comparator=m, p_flip=.005, p_t=.001)
        rows = matched.table10(results)
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(r["p_t_holm12"] == .012 and r["p_flip_holm12"] == .06 for r in rows))

    def test_exact_sign_flips_include_ties(self):
        from itertools import product
        import numpy as np
        from reproduction.paper.matched import flip_p

        for v in ([0., .5, -.125, -.125], [.5, 0., -.5], [0.] * 4, [.125, -.25, -.375]):
            values = np.array(v)
            expected = sum(abs(values @ signs) >= abs(values.sum())
                           for signs in product([-1, 1], repeat=len(v))) / 2**len(v)
            for resolution in (None, 28000):
                self.assertEqual(flip_p(values, resolution), expected)
