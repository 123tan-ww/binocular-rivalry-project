"""核对讲解所用的换手状态、原样回放及逐种子相关。"""

from collections import defaultdict
import unittest

import numpy as np

from experiments.common import results_dir
from experiments import m3_noise_and_adaptation as m3
from experiments import m6_switch_replay as replay
from rivalry.io import read_csv


class ReplayTests(unittest.TestCase):
    def test_slow_state_matches_euler(self):
        activity = np.random.default_rng(13).random((60, 2))
        a = [np.array(m3.INITIAL[2:])]
        for u in activity[:-1]:
            a.append(a[-1] + (m3.COARSE_STEP/200) * (u-a[-1]))
        np.testing.assert_allclose(replay.reconstruct_adaptation(activity, 200), a, atol=1e-13)

    def test_identical_initial_adaptation_leaves_all_branches_unchanged(self):
        u = np.array([[.45, .55], [.48, .52]])
        a = np.array([[.6, .4], [.6, .4]])
        durations = replay.replay(u, a, lambda j: np.array([[.9, -.9], [.9, -.9]]),
                                  np.zeros(2), m3.model_params(.5))
        np.testing.assert_allclose(durations, np.repeat(durations[:, :1], 4, axis=1))
        self.assertTrue((durations > 0).all())

    def test_original_and_summary(self):
        folder = results_dir("m6")
        pairs = read_csv(folder / "data/adjacent_pairs.csv")
        rows = read_csv(folder / "replay/switches.csv")
        runs = defaultdict(list)
        for pair, row in zip(pairs, rows, strict=True):
            for k in ("g", "sigma", "seed", "episode", "current_s"):
                self.assertEqual(row[k], pair[k])
            self.assertEqual(row["old_side"], pair["side"])
            self.assertAlmostEqual(float(row["original"]), float(pair["next_s"]), delta=1e-8)
            runs[row["g"], row["sigma"], row["seed"]].append(row)
        for r in read_csv(folder / "replay/by_seed.csv"):
            run = runs.pop((r["g"], r["sigma"], r["seed"]))
            self.assertEqual(len(run), int(r["pairs"]))
            for key in replay.BRANCHES:
                x = [float(v["current_s"]) for v in run]
                y = [float(v[key]) for v in run]
                self.assertAlmostEqual(np.corrcoef(x, y)[0, 1], float(r["r_" + key]))
        self.assertFalse(runs)
