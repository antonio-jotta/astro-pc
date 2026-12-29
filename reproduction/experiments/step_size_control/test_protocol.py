"""Fast checks of Experiment B's design and statistics. No training required."""
import math
import unittest

from analyze import ARMS, adjust_holm, paired_summary
from protocol import MODES, PILOT, RATES, SEEDS, config
from run import check_pairs
from tune import select_rate


class ProtocolTests(unittest.TestCase):
    def test_components(self):
        self.assertEqual(tuple(MODES), ARMS)
        for arm, mode in MODES.items():
            rate = 0.075 if arm in "ABC" else 0.45
            cfg = config(0, mode, rate)
            pc = cfg.make_method_cfg()
            self.assertEqual((cfg.batch_size, cfg.epochs, pc.infer_steps), (64, 3, 50))
            self.assertEqual((pc.lr_weights, pc.state_lr, pc.beta), (rate, 0.025, 3.0))
            self.assertEqual(pc.frac_memory_len, 0 if arm in "AD" else 2)
            self.assertEqual((pc.frac_rho, pc.frac_normalize), (0.85, True))
            controller = pc.astro_controller
            for value in (controller.enabled, controller.state_coupling_enabled, controller.leak_enabled):
                self.assertEqual(value, arm in "CFG")
            self.assertEqual(cfg.phago_enabled, arm in "CG")
            self.assertEqual(controller.phago_enabled, cfg.phago_enabled)

    def test_pilot(self):
        self.assertTrue(set(PILOT).isdisjoint(SEEDS))
        rows = [dict(rate=r, seed=s, validation_ce=0.5) for r in RATES for s in PILOT]
        self.assertEqual(select_rate(rows)[0], min(RATES))
        rows[0]["validation_ce"] = float("nan")
        rows[-1]["validation_ce"] = 0.1
        best, grid = select_rate(rows)
        self.assertEqual(best, RATES[-1])
        self.assertEqual(grid[0]["valid"], 7)
        self.assertIsNone(grid[0]["mean_validation_ce"])
        with self.assertRaises(ValueError):
            select_rate(rows[1:])
        with self.assertRaises(ValueError):
            select_rate(rows + [rows[-1]])

    def test_pairing(self):
        row = dict(seed=5, updates=32, init_sha256="init", order_sha256="order")
        check_pairs([row, row.copy()])
        for name in ("init_sha256", "order_sha256"):
            with self.assertRaises(ValueError):
                check_pairs([row, dict(row, **{name: "different"})])

    def test_intervals_and_holm(self):
        row = paired_summary("G-E", "test_accuracy_pp", [-1.0, 0.0, 1.0] * 8 + [0.0], "test")
        self.assertEqual((row["wins"], row["ties"], row["losses"]), (8, 9, 8))
        # Sixteen unit squared deviations, 24 degrees of freedom, 25 pairs.
        radius = 2.06389856 * math.sqrt(16 / 24) / 5
        self.assertAlmostEqual(row["ci95_high"], radius)
        self.assertAlmostEqual(row["ci95_low"], -radius)
        rows = [dict(family="test", p_t=p) for p in (0.011, 0.01, 0.09)]
        adjust_holm(rows, "test")
        self.assertEqual([r["p_holm"] for r in rows], [0.03, 0.03, 0.09])


if __name__ == "__main__":
    unittest.main()
