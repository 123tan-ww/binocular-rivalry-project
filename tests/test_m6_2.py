"""M6.2 数据隔离、时间对齐与留出误差复核。"""

from collections import defaultdict
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments import m6_2_switch_prediction as exp
from experiments.common import results_dir
from rivalry.io import read_csv


def table(name):
    return read_csv(results_dir("m6_2") / "data" / (name + ".csv"))


class PredictionTests(unittest.TestCase):
    def test_only_current_noise(self):
        noise = Mock(return_value=np.array([[.12, -.07]]))
        fake = (np.array([2, 1]), np.array([1., 2.]), np.array([[.48, .52]]),
                np.array([[.6, .3]]), noise, np.array([.0004]), None)
        with patch.object(exp.replay, "switch_states", return_value=fake):
            row, = exp.extract((.3, .12, exp.TEST[0]))
        noise.assert_called_once_with(0)
        self.assertEqual((row["prev_s"], row["next_s"], row["noise_new"]), (1., 2., -.07))
        self.assertAlmostEqual(row["d"], .3)

    def test_no_test_targets_required_and_known_elapsed_added(self):
        train = dict(elapsed_s=np.zeros(4), d=np.arange(4.), next_s=np.array([1., 2., 5., 10.]))
        test = dict(elapsed_s=np.array([.0003]), d=np.array([4.]))
        for features in exp.FEATURES.values():
            self.assertTrue(set(features) <= set(exp.STATE + ("prev_s",)))
        fit, _, _ = exp.predict(train, test, ("d",), 2)
        self.assertAlmostEqual(fit[0], 17.0003)
        base, _, _ = exp.predict(train, test, (), 1)
        self.assertAlmostEqual(base[0], 4.5003)

    def test_split_alignment_and_m61_reference(self):
        known = read_csv(results_dir("m6_1") / "data/switches.csv")
        rows = table("switches")
        self.assertFalse(set(exp.TEST) & set(exp.TRAIN))
        for g, sigma, _ in exp.FOCUS:
            for split, seeds in (("train", exp.TRAIN), ("test", exp.TEST)):
                selected = [r for r in rows if r["split"] == split and float(r["g"]) == g]
                self.assertEqual({int(r["seed"]) for r in selected}, set(seeds))
                self.assertEqual({float(r["sigma"]) for r in selected}, {sigma})
        for a, b in zip(known, (r for r in rows if r["split"] == "train"), strict=True):
            for key in ("g", "seed", "episode", "prev_s", "d", "s", "old_side"):
                self.assertEqual(a[key], b[key])
            self.assertAlmostEqual(float(a["original"]), float(b["next_s"]), delta=1e-8)
        for a, b in zip((r for r in rows if r["split"] == "test"), table("predictions"), strict=True):
            for key in ("g", "seed", "episode", "next_s"):
                self.assertEqual(a[key], b[key])
            self.assertGreaterEqual(float(a["u_new"])-float(a["u_old"]), .02-1e-10)
            self.assertTrue(0 <= float(a["elapsed_s"]) <= exp.replay.DT)

    def test_scores_and_contrasts_recomputed_from_forecasts(self):
        observed = defaultdict(list)
        for row in table("predictions"):
            observed[row["g"], row["seed"]].append(row)
        groups = defaultdict(dict)
        for entry in table("by_seed"):
            g, deg, model, seed = (entry[k] for k in ("g", "degree", "model", "seed"))
            column = "p"+deg+"_"+model
            errors = np.array([float(r[column])-float(r["next_s"]) for r in observed[g, seed]])
            self.assertEqual(len(errors), int(entry["pairs"]))
            rmse = np.sqrt(np.mean(errors**2))
            self.assertAlmostEqual(rmse, float(entry["rmse_s"]))
            self.assertAlmostEqual(np.mean(abs(errors)), float(entry["mae_s"]))
            groups[g, deg, model][int(seed)] = rmse
        for row in table("summary"):
            values = groups[row["g"], row["degree"], row["model"]]
            self.assertEqual(set(values), set(exp.TEST))
            self.assertAlmostEqual(np.mean(list(values.values())), float(row["rmse_s"]))
        for row in table("contrasts"):
            before, after = (groups[row["g"], row["degree"], row[k]] for k in ("before", "after"))
            gains = [1000*(before[s]-after[s]) for s in exp.TEST]
            self.assertAlmostEqual(np.mean(gains), float(row["gain_ms"]))
            self.assertEqual(sum(v > 0 for v in gains), int(row["improved"]))

    def test_bootstrap_preserves_pairs(self):
        before = np.array([1., 3., 9.])
        sample = np.random.default_rng(0).integers(3, size=(100, 3))
        result = exp.paired_gain(before, before-.002, sample)
        for key in ("gain_ms", "lo_ms", "hi_ms"):
            self.assertAlmostEqual(result[key], 2.)
