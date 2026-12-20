"""从每个完整段独立核验连续反馈、分窗统计和标定敏感性。"""
import unittest
from collections import defaultdict
from itertools import groupby

import numpy as np
from experiments import m6_4_closed_loop as m
from experiments import m6_5_persistence as long_run
from experiments import m6_6_center_sensitivity as centers
from experiments.common import results_dir
from rivalry.io import read_csv


def table(key, name):
    return read_csv(results_dir(key) / "data" / (name+".csv"))


class ContinuousTests(unittest.TestCase):
    def test_roles_bounds_and_noop(self):
        for sign in (-1, 1):
            for a, b in ((.25, .62), (.11, .02), (.94, .99)):
                for k in m.SCALES:
                    x, y, d, used, clipped = m.update(a, b, sign, k, .35)
                    self.assertAlmostEqual(x+y, a+b)
                    self.assertAlmostEqual(sign*(y-x), used)
                    self.assertTrue(0 <= x <= 1 and 0 <= y <= 1)
                    self.assertEqual(d, sign*(b-a))
                    if k == 1:
                        self.assertEqual((x, y), (a, b))
                    if not clipped:
                        self.assertAlmostEqual(used, .35+k*(d-.35))

    def test_causal_simulation_prefix(self):
        n = m.ou_noise(3102, .12, .1, 41000, tau=10)
        first = m.simulate(.5, n[:32000], -1., .29)
        self.assertGreater(len(first), 1)
        self.assertEqual(first, m.simulate(.5, n, -1., .29)[:len(first)])

    def test_unmodified_matches_m63(self):
        runs = {(r["g"], r["seed"], int(r["episode"])): r for r in table("m6_4", "episodes")
                if float(r["scale"]) == 1}
        ref = [r for r in table("m6_3", "switches") if r["cohort"] == "new"]
        self.assertEqual(len(runs), len(ref)+len(m.FOCUS)*len(m.COHORTS["new"]))
        for r in ref:
            g, seed, i = r["g"], r["seed"], int(r["episode"])
            self.assertAlmostEqual(float(runs[g, seed, i]["duration_s"]), float(r["prev_s"]), delta=1e-8)
            self.assertAlmostEqual(float(runs[g, seed, i+1]["duration_s"]), float(r["t_original"]), delta=1e-8)

    def test_episodes_and_aggregates(self):
        def key(r):
            return r.get("factor", "1"), r["g"], r["scale"], r["seed"]
        def group(r):
            return r.get("factor", "1"), r["g"], r["scale"], r["block"]
        for name, seeds, blocks in (("m6_4", m.COHORTS["new"], 0), ("m6_5", long_run.SEEDS, 4),
                                    ("m6_6", centers.SEEDS, 0)):
            stats = table(name, "by_seed")
            groups = defaultdict(list)
            for r in stats:
                groups[group(r)].append(r)
            records = {(*key(r), int(r["block"])): r for r in stats}
            events = table(name, "episodes")
            self.assertTrue(events)
            for identity, rows in groupby(events, key):
                a = np.array([[float(r[f]) for f in ("start_s", "duration_s", "side", "total", "used_d")]
                              for r in rows])
                start, t, sides, s, d = a.T
                np.testing.assert_allclose(start[1:], start[:-1]+t[:-1], atol=1e-10, rtol=0)
                self.assertTrue(np.all(sides[1:] != sides[:-1]))
                self.assertTrue(np.all(abs(d) <= np.minimum(s, 2-s)+1e-12))
                for block in range(blocks+1):
                    r = records.pop((*identity, block))
                    y = t if not block else t[(start >= (block-1)*300) & (start+t <= block*300)]
                    self.assertEqual(int(r["n"]), len(y))
                    self.assertAlmostEqual(float(r["cv"]), y.std(ddof=1)/y.mean())
                    for k in (1, 2, 5):
                        self.assertAlmostEqual(float(r[f"r{k}"]), np.corrcoef(y[:-k], y[k:])[0, 1])
            self.assertFalse(records)
            for item in table(name, "summary"):
                rows = groups.pop(group(item))
                self.assertEqual({int(r["seed"]) for r in rows}, set(seeds))
                self.assertEqual(int(item["segments"]), sum(int(r["n"]) for r in rows))
                self.assertAlmostEqual(float(item["r1"]), np.mean([float(r["r1"]) for r in rows]))
            self.assertFalse(groups)

    def test_center_independent_control(self):
        groups = defaultdict(list)
        for r in table("m6_6", "by_seed"):
            if float(r["scale"]) == 1:
                groups[r["g"], r["seed"]].append(r["r1"])
        self.assertEqual(len(groups), 24)
        for values in groups.values():
            self.assertEqual(len(values), 3)
            self.assertEqual(len(set(values)), 1)
