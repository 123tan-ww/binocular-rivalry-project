"""M6.3：核验差值变换、共用交接、回放及配对统计。"""

from collections import defaultdict
import unittest

import numpy as np

from experiments import m6_3_adaptation_scaling as exp
from experiments.common import results_dir
from rivalry.io import read_csv


def table(name):
    return read_csv(results_dir("m6_3") / "data" / (name + ".csv"))


class ScalingTests(unittest.TestCase):
    def test_centered_scaling_preserves_sum_and_signed_deviation(self):
        a = np.array([[.65, .35], [.40, .55], [.73, .32]])
        states, outside = exp.interventions(a)
        self.assertFalse(outside.any())
        d, s = exp.components(a)
        for j, k in enumerate(exp.SCALES):
            dj, sj = exp.components(states[:, j])
            np.testing.assert_allclose(dj-d.mean(), k*(d-d.mean()), atol=1e-14)
            np.testing.assert_allclose(sj, s)
        np.testing.assert_array_equal(states[:, exp.ORIGINAL], a)

    def test_bounds_both_sides_of_one_and_invalid_input(self):
        a = np.array([[.1, .2], [.9, 1.], [.95, .05], [.9, .1]])
        states, outside = exp.interventions(a)
        self.assertTrue(outside[0, 0] and outside[1, 0] and outside[2, -1])
        self.assertGreaterEqual(states.min(), 0.)
        self.assertLessEqual(states.max(), 1.)
        d, s = exp.components(states)
        np.testing.assert_allclose(d[:2, 0], [.3, .1])
        np.testing.assert_allclose(s, np.broadcast_to(a.sum(axis=1)[:, None], s.shape))
        with self.assertRaises(ValueError):
            exp.interventions(np.array([[1.2, .3]]))

    def test_m61_shared_arms_and_sets(self):
        ref = read_csv(results_dir("m6_1") / "data/switches.csv")
        rows = table("switches")
        self.assertFalse(set(exp.COHORTS["m61"]) & set(exp.COHORTS["new"]))
        for old, now in zip(ref, (r for r in rows if r["cohort"] == "m61"), strict=True):
            for key in ("g", "sigma", "seed", "episode", "prev_s", "old_side", "d", "s"):
                self.assertEqual(old[key], now[key])
            for left, right in (("original", "t_original"), ("fix_d", "t_fixed")):
                self.assertAlmostEqual(float(old[left]), float(now[right]), delta=1e-8)
        for a in table("audit"):
            self.assertLess(float(a["max_error_s"]), 1e-8)
            self.assertGreaterEqual(float(a["min_a"]), 0)
            self.assertLessEqual(float(a["max_a"]), 1)
            self.assertLess(float(a["longest_s"]), exp.replay.HORIZON)

    def test_scores_from_saved_switches(self):
        groups = defaultdict(list)
        for r in table("switches"):
            groups[r["cohort"], r["g"], r["seed"]].append(r)
        scores = {(r["cohort"], r["g"], r["seed"], r["sample"], float(r["scale"])): r
                  for r in table("by_seed")}
        for key, rows in groups.items():
            d, s, prev = np.array([[float(r[k]) for k in ("d", "s", "prev_s")] for r in rows]).T
            bound = np.minimum(s, 2-s)
            expected = d.mean() + np.outer(d-d.mean(), exp.SCALES)
            valid = (abs(expected) <= bound[:, None]).all(axis=1)
            np.testing.assert_array_equal(valid, [int(r["common"]) for r in rows])
            for j, arm in enumerate(exp.ARMS):
                applied = [float(r["d_"+arm]) for r in rows]
                np.testing.assert_allclose(applied, np.clip(expected[:, j], -bound, bound), atol=1e-14)
                t = np.array([float(r["t_"+arm]) for r in rows])
                for sample, use in (("common", valid), ("bounded", np.ones(len(t), bool))):
                    record = scores.pop((*key, sample, exp.SCALES[j]))
                    self.assertEqual(int(record["pairs"]), use.sum())
                    self.assertAlmostEqual(float(record["r"]), np.corrcoef(prev[use], t[use])[0, 1])
                    q1, q3 = np.quantile(prev[use], [.25, .75])
                    gap = t[use & (prev > q3)].mean()-t[use & (prev <= q1)].mean()
                    self.assertAlmostEqual(float(record["gap_s"]), gap)
        self.assertFalse(scores)

    def test_seed_weighting_and_paired_differences(self):
        values = defaultdict(dict)
        for r in table("by_seed"):
            values[r["cohort"], r["g"], r["sample"], float(r["scale"])][int(r["seed"])] = float(r["r"])
        for row in table("summary"):
            v = values[row["cohort"], row["g"], row["sample"], float(row["scale"])]
            self.assertEqual(set(v), set(exp.COHORTS[row["cohort"]]))
            self.assertAlmostEqual(np.mean(list(v.values())), float(row["r"]))
        for row in table("contrasts"):
            before, after = (values[row["cohort"], row["g"], row["sample"], float(row[k])]
                             for k in ("lower", "upper"))
            delta = np.array([after[k]-before[k] for k in sorted(before)])
            self.assertAlmostEqual(delta.mean(), float(row["mean"]))
            self.assertEqual(int((delta > 0).sum()), int(row["increased"]))
            indices = np.random.default_rng(exp.BOOT_SEED).integers(len(delta), size=(exp.DRAWS, len(delta)))
            np.testing.assert_allclose(np.percentile(delta[indices].mean(axis=1), [2.5, 97.5]),
                                       [float(row["lo"]), float(row["hi"])])

    def test_example_trace_first_crossings(self):
        g, _, seed, episodes = exp.EXAMPLES
        examples = {int(r["episode"]): r for r in table("switches")
                    if int(r["seed"]) == seed and float(r["g"]) == g}
        paths = defaultdict(list)
        for r in table("traces"):
            paths[int(r["episode"]), float(r["scale"])].append((float(r["time_s"]), float(r["advantage"])))
        for episode in episodes:
            for k in (1., -1.):
                t, diff = np.array(paths.pop((episode, k))).T
                self.assertTrue(np.all(np.diff(t) > 0))
                self.assertTrue(np.all(diff[:-1] > -exp.m3.THRESHOLD))
                self.assertEqual(diff[-1], -exp.m3.THRESHOLD)
                arm = exp.ARMS[exp.SCALES.index(k)]
                self.assertAlmostEqual(t[-1], float(examples[episode]["t_"+arm]), delta=1e-8)
        self.assertFalse(paths)
