"""M6.1 分量干预、配对回放与统计复核。"""

from collections import defaultdict
import unittest

import numpy as np

from experiments import m6_1_adaptation_components as m
from experiments.common import results_dir
from rivalry.io import read_csv


class ComponentTests(unittest.TestCase):
    def test_signed_round_trip_and_independent_interventions(self):
        a = np.array([[.70, .30], [.26, .64], [.61, .47]])
        d, s = m.components(a)
        self.assertLess(d[1], 0)
        np.testing.assert_allclose(m.restore(d, s), a)
        states = m.interventions(a)
        actual_d, actual_s = m.components(states)
        for j, (keep_d, keep_s) in enumerate(((True, True), (False, True), (True, False), (False, False))):
            np.testing.assert_allclose(actual_d[:, j], d if keep_d else d.mean())
            np.testing.assert_allclose(actual_s[:, j], s if keep_s else s.mean())
        np.testing.assert_allclose(states[:, 3], np.tile(a.mean(0), (len(a), 1)))
        np.testing.assert_allclose(actual_d[:, 4:] - d[:, None],
                                   np.tile([-m.EPS, m.EPS, 0., 0.], (len(a), 1)), atol=1e-14)
        np.testing.assert_allclose(actual_s[:, 4:] - s[:, None],
                                   np.tile([0., 0., -m.EPS, m.EPS], (len(a), 1)), atol=1e-14)

    def test_bad_states_and_degenerate_pairs_are_rejected(self):
        with self.assertRaises(ValueError):
            m.interventions(np.array([[.999, .4], [.01, .4]]))
        with self.assertRaises(ValueError):
            m.corr(np.ones(12), np.arange(12))

    def test_replay_matches_m6_for_both_shared_branches(self):
        old = read_csv(results_dir("m6") / "replay/switches.csv")
        rows = read_csv(results_dir("m6_1") / "data/switches.csv")
        for ref, row in zip(old, (r for r in rows if r["cohort"] == "m3"), strict=True):
            for name in ("g", "sigma", "seed", "episode", "old_side"):
                self.assertEqual(ref[name], row[name])
            for key, other in (("current_s", "prev_s"), ("original", "original"), ("reset_both", "fix_both")):
                self.assertAlmostEqual(float(ref[key]), float(row[other]), delta=1e-8)

    def test_saved_correlations_and_paired_contrasts(self):
        data = results_dir("m6_1") / "data"
        by_seed = defaultdict(list)
        for row in read_csv(data / "switches.csv"):
            by_seed[row["cohort"], row["g"], row["seed"]].append(row)
        grouped = defaultdict(list)
        for run in read_csv(data / "by_seed.csv"):
            key = run["cohort"], run["g"], run["seed"]
            rows = by_seed.pop(key)
            self.assertEqual(len(rows), int(run["pairs"]))
            if key[0] == "new":
                self.assertIn(int(key[2]), m.NEW_SEEDS)
            self.assertLess(float(run["max_error_s"]), 1e-8)
            t = [float(r["prev_s"]) for r in rows]
            for branch in m.ARMS:
                y = [float(r[branch]) for r in rows]
                self.assertAlmostEqual(np.corrcoef(t, y)[0, 1], float(run["r_"+branch]))
            for k in ("d", "s"):
                delta = [abs(float(r[k+"_plus"])-float(r[k+"_minus"])) for r in rows]
                self.assertAlmostEqual(np.mean(delta), float(run["probe_abs_"+k+"_s"]))
            grouped[key[:2]].append(run)
        self.assertFalse(by_seed)
        for summary in read_csv(data / "summary.csv"):
            runs = grouped.pop((summary["cohort"], summary["g"]))
            diff = np.array([float(r["r_fix_s"])-float(r["r_fix_d"]) for r in runs])
            self.assertAlmostEqual(diff.mean(), float(summary["extra_drop_d"]))
            self.assertEqual(int(summary["extra_drop_d_positive"]), np.count_nonzero(diff > 0))
            self.assertEqual(sum(int(r["pairs"]) for r in runs), int(summary["pairs"]))
            if summary["cohort"] == "new":
                self.assertEqual({int(r["seed"]) for r in runs}, set(m.NEW_SEEDS))
        self.assertFalse(grouped)

    def test_seed_bootstrap_preserves_paired_difference(self):
        rows = [dict(cohort="test", g=.3, sigma=.12, seed=i, pairs=10+i,
                     min_a=.1, max_a=.9, max_error_s=0., drop_d=x+.2, drop_s=x, extra_drop_d=.2)
                for i, x in enumerate((.1, .2, -.1))]
        r = m.summarize(rows)[0]
        self.assertAlmostEqual(r["extra_drop_d_lo"], .2)
        self.assertAlmostEqual(r["extra_drop_d_hi"], .2)
        self.assertAlmostEqual(r["drop_s"], .2/3)
