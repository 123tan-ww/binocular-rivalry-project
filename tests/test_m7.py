"""M7：独立校准、动力学步进、试次配对、异常状态及表格复核。"""
import unittest
from collections import defaultdict

import numpy as np
from experiments import m7_noisy_withdrawal as m
from experiments.common import results_dir
from rivalry.io import read_csv


def table(name):
    return read_csv(results_dir("m7")/"data"/(name+".csv"))


class WithdrawalTests(unittest.TestCase):
    def test_euler_matches_reference_both_models_and_phases(self):
        for model, (module, p, initial, _) in m.SETUPS.items():
            for gap in (0, 1):
                n = np.array([[0., 0.], [.06, -.02]])
                values, steps, loss = m.evolve(initial, model, .6, memoryview(n), 1, 1, .1, 0, gap)
                inputs = (.66, -.02 if gap else .58)
                expected = np.array(initial) + .1*module.rates(initial, inputs, p)
                np.testing.assert_allclose(values, expected)
                self.assertEqual(steps, 1)
                self.assertIsNone(loss)

    def test_unobserved_status_accounting(self):
        rows = [dict(status=s, remaining_s=None) for s in
                ("no_onset", "lost_during_withdrawal", "no_switch_in_window")]
        rows.extend(dict(status="switch_observed", remaining_s=x) for x in (1., 3.))
        st = m.statistics(rows)
        self.assertEqual(st["mean_s"], 2.)
        self.assertEqual(st["trials"], 5)
        self.assertEqual(st["switch_observed"], 2)
        self.assertEqual(st["no_switch_in_window"], 1)
        self.assertAlmostEqual(st["cv"], np.sqrt(2)/2)

    def test_baseline_selection_and_split(self):
        self.assertFalse(set(m.CAL) & set(m.TEST))
        data = defaultdict(list)
        for row in table("calibration_trials"):
            self.assertIn(int(row["seed"]), m.CAL)
            self.assertEqual(float(row["fraction"]), 0)
            data[row["model"], row["protocol"], row["sigma"]].append(float(row["remaining_s"]))
        selected = {}
        for row in table("calibration"):
            a = np.array(data.pop((row["model"], row["protocol"], row["sigma"])))
            self.assertEqual(len(a), len(m.CAL))
            self.assertAlmostEqual(a.mean(), float(row["mean_s"]))
            self.assertAlmostEqual(abs(a.std(ddof=1)/a.mean()-m.BASE_CV), float(row["cv_error"]))
            if row["selected"] == "1":
                selected[row["model"], row["protocol"]] = row["sigma"]
        self.assertFalse(data)
        for model in m.SETUPS:
            main = [r for r in table("calibration") if r["protocol"] == "main" and r["model"] == model]
            self.assertEqual(len(main), len(m.GRID))
            best = min(main, key=lambda r: float(r["cv_error"]))
            for protocol in m.PROTOCOLS:
                self.assertEqual(selected[model, protocol], best["sigma"])

    def test_paired_trials_and_summary(self):
        groups, starts = defaultdict(list), defaultdict(set)
        for r in table("trials"):
            k = r["model"], r["protocol"]
            groups[*k, r["fraction"]].append(r)
            starts[*k, r["seed"]].add(tuple(r[f] for f in ("start_s", "u_a", "u_b", "slow_a", "slow_b")))
        self.assertTrue(all(len(v) == 1 for v in starts.values()))
        self.assertEqual(len(groups), 24)
        for r in table("summary"):
            model, protocol, f = r["model"], r["protocol"], r["fraction"]
            batch = groups[model, protocol, f]
            self.assertEqual(tuple(int(x["seed"]) for x in batch), m.TEST)
            for key in ("switch_observed", "lost_during_withdrawal", "no_switch_in_window", "no_onset"):
                self.assertEqual(int(r[key]), sum(x["status"] == key for x in batch))
            a = np.array([float(x["remaining_s"]) for x in batch if x["status"] == "switch_observed"])
            base = np.mean([float(x["remaining_s"]) for x in groups[model, protocol, "0"]])
            self.assertAlmostEqual(float(r["normalized"]), a.mean()/base)
            self.assertAlmostEqual(float(r["cv"]), a.std(ddof=1)/a.mean())
            self.assertLessEqual(float(r["lo"]), float(r["normalized"]))
            self.assertGreaterEqual(float(r["hi"]), float(r["normalized"]))

    def test_control_and_fixed_gap(self):
        summary = table("summary")
        for r in table("zero_noise"):
            target = next(v for v in summary if v["model"] == r["model"] and v["fraction"] == r["fraction"])
            self.assertAlmostEqual(float(r["remaining_s"])/1.5, float(target["deterministic"]), delta=.001)
        matched = [r for r in table("trials") if r["protocol"] == "main"]
        for a, b in zip(table("fixed_gap_trials"), matched, strict=True):
            for key in ("seed", "model", "fraction", "start_s", "sigma", "u_a", "u_b", "slow_a", "slow_b"):
                self.assertEqual(a[key], b[key])
            self.assertAlmostEqual(float(a["gap_s"]), 1.5*float(a["fraction"]))
            if float(a["fraction"]) == 0:
                self.assertEqual(a["remaining_s"], b["remaining_s"])
        for item in table("duration_control"):
            rows = table("fixed_gap_trials") if item["schedule"] == "original" else matched
            values = [float(x["remaining_s"]) for x in rows if x["model"] == item["model"]
                      and x["fraction"] == item["fraction"] and x["status"] == "switch_observed"]
            self.assertAlmostEqual(np.mean(values), float(item["mean_s"]))

    def test_saved_first_trial_replays(self):
        row = table("trials")[0]
        baseline = next(r for r in table("calibration") if r["model"] == row["model"]
                        and r["protocol"] == "main" and r["selected"] == "1")
        job = (row["model"], float(row["drive"]), int(row["seed"]), float(row["sigma"]),
               "main", float(baseline["mean_s"])/m.UNIT)
        for actual, saved in zip(m.trial(job), table("trials")[:4], strict=True):
            self.assertEqual(actual["status"], saved["status"])
            self.assertAlmostEqual(actual["remaining_s"], float(saved["remaining_s"]))
