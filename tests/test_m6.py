"""M6 的序列边界、置换统计和已保存的独立仿真。"""

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments import m6_serial_correlation as m6
from experiments.common import results_dir
from rivalry.io import read_csv, write_csv


class SerialTests(unittest.TestCase):
    def test_pearson_and_missing_values(self):
        x = np.random.default_rng(17).normal(size=40)
        for k in m6.LAGS:
            self.assertAlmostEqual(float(m6.lag_r(x, k)), np.corrcoef(x[:-k], x[k:])[0, 1])
        self.assertTrue(np.isnan(m6.lag_r(np.arange(m6.MIN_PAIRS), 1)))
        self.assertTrue(np.isnan(m6.lag_r(np.full(23, .7), 2)))
        self.assertTrue(np.isnan(m6.lag_r(np.array([]), 1)))

    def test_permutations_preserve_each_side(self):
        t = np.arange(1., 24.)
        sides = np.arange(len(t)) % 2 + 1
        samples = m6.shuffle_sides(sides, t, np.random.default_rng(3), 50)
        np.testing.assert_equal(samples[0], t)
        self.assertTrue(np.any(samples[1:] != t))
        for side in (1, 2):
            expected = np.tile(t[sides == side], (51, 1))
            np.testing.assert_equal(np.sort(samples[:, sides == side]), expected)

    def test_no_cross_seed_pairs_or_weighting_by_length(self):
        # 长的严格递增，短的在高低之间交替。两条的 r1 分别为 +1 和 -1。
        times = (np.arange(1., 51.), np.resize([2., 7.], m6.MIN_PAIRS + 1), np.array([]))
        runs = {i: (np.arange(len(t)) % 2 + 1, t) for i, t in enumerate(times)}
        _, summary = m6.analyze_group(m6.FOCUS[0], runs, np.random.default_rng(0), 19)
        self.assertEqual(summary[0]["pairs"], 49 + m6.MIN_PAIRS)
        self.assertEqual(summary[0]["seeds_used"], 2)
        self.assertAlmostEqual(summary[0]["mean_r"], 0.)
        self.assertEqual(summary[1]["seeds_used"], 1)

    def test_incomplete_series_is_rejected(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            key = dict(g=.3, sigma=.12, detector="confirmed", seed=8)
            write_csv(data / "per_seed.csv", [dict(**key, n=2)])
            write_csv(data / "dominance_episodes.csv", [
                dict(**key, side=1, episode=1, duration_seconds=1.4),
                dict(**key, side=2, episode=3, duration_seconds=1.1)])
            with self.assertRaises(ValueError):
                m6.load_series(data)

    def test_saved_results_match_m3(self):
        groups = m6.load_series(results_dir("m3") / "data")
        data = results_dir("m6") / "data"
        summary = read_csv(data / "lag_summary.csv")
        self.assertEqual(len(summary), len(groups) * len(m6.LAGS))
        for r in summary:
            k = int(r["lag"])
            condition = (float(r["g"]), float(r["sigma"]), r["detector"])
            samples = [t for _, t in groups[condition].values() if len(t) - k >= m6.MIN_PAIRS]
            self.assertEqual(len(samples), int(r["seeds_used"]))
            if not samples:
                self.assertEqual(r["mean_r"], "")
                continue
            expected = np.mean([np.corrcoef(t[:-k], t[k:])[0, 1] for t in samples])
            self.assertAlmostEqual(float(r["mean_r"]), expected)
            self.assertEqual(int(r["null_n"]), m6.PERMUTATIONS)
            self.assertLessEqual(float(r["p_two_sided"]), float(r["p_holm"]))
            self.assertLessEqual(float(r["p_holm"]), 1.)

    def test_permutation_reference_and_correction(self):
        x = np.random.default_rng(4).normal(size=37)
        sides = np.arange(len(x)) % 2 + 1
        runs = {10: (sides, x)}
        _, rows = m6.analyze_group(m6.FOCUS[0], runs, np.random.default_rng(2), 99)
        samples = m6.shuffle_sides(sides, x, np.random.default_rng(2), 99)
        rs = np.array([np.corrcoef(v[:-1], v[1:])[0, 1] for v in samples])
        np.testing.assert_allclose([rows[0]["null_low"], rows[0]["null_high"]],
                                   np.quantile(rs[1:], [.025, .975]))
        self.assertAlmostEqual(rows[0]["p_two_sided"], min(1, 2 * min(sum(rs <= rs[0]), sum(rs >= rs[0])) / 100))
        ranked = sorted(rows, key=lambda row: row["p_two_sided"])
        for i, row in enumerate(ranked):
            expected = max((len(ranked)-j) * r["p_two_sided"] for j, r in enumerate(ranked[:i+1]))
            self.assertAlmostEqual(row["p_holm"], min(1., expected))

    def test_control_episodes_reproduce_saved_correlations(self):
        data = results_dir("m6") / "data"
        values = defaultdict(list)
        for row in read_csv(data / "control_episodes.csv"):
            values[row["tau_a"], row["tau_n"], row["seed"]].append(float(row["duration_seconds"]))
        self.assertEqual(len(values), 5 * len(m6.CONTROL_SEEDS))
        for row in read_csv(data / "control_seeds.csv"):
            t = values.pop((row["tau_a"], row["tau_n"], row["seed"]))
            self.assertEqual(len(t), int(row["episodes"]))
            for k in (1, 2):
                self.assertAlmostEqual(float(row[f"r{k}"]), np.corrcoef(t[:-k], t[k:])[0, 1])
        self.assertFalse(values)
