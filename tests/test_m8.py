"""交叉验证六变量模型、扫描判据、留出结果和离线模拟器。"""
import json
import shutil
import subprocess
import unittest
from collections import Counter

import numpy as np

from experiments import m8_mixed_feedback as m
from experiments.common import ROOT, results_dir
from experiments.m8_grid import tail
from rivalry.io import read_csv
from rivalry.models import adaptation, depression, mixed


def table(name):
    return read_csv(results_dir("m8")/"data"/(name+".csv"))


class MixedTests(unittest.TestCase):
    def test_reduced_trajectories(self):
        for name, module, params, keep in [
            ("adaptation", adaptation, adaptation.Parameters(beta=.6, g=.1), [0, 1, 2, 3]),
            ("depression", depression, depression.Parameters(theta=.2, gamma=.15), [0, 1, 4, 5])
        ]:
            with self.subTest(name=name):
                drive = (.79, .789) if name == "adaptation" else (.695, .694)
                a = mixed.simulate(m.params(name), drive, m.INITIAL, 800, m.TIGHT_SOLVER)
                b = module.simulate(params, drive, np.array(m.INITIAL)[keep], 800, m.TIGHT_SOLVER)
                np.testing.assert_allclose(a.state[:, keep], b.state, atol=2e-8, rtol=0)
                if name == "adaptation":
                    self.assertTrue(np.all(a.state[:, 4:] == 1))

    def test_symmetry_and_derivatives(self):
        state = np.array([.62, .17, .44, .34, .85, .96])
        inputs, p = (.6, .5), m.params("mixed")
        perm = [1, 0, 3, 2, 5, 4]
        f = lambda x: mixed.rates(x, inputs, p)
        np.testing.assert_allclose(f(state)[perm], mixed.rates(state[perm], inputs[::-1], p))
        jac = np.array([(f(state+v)-f(state-v))/2e-6 for v in np.eye(6)*1e-6]).T
        np.testing.assert_allclose(mixed.jacobian(state, inputs, p), jac, atol=1e-8)
        eq = mixed.symmetric_equilibrium(.56, p)
        np.testing.assert_allclose(mixed.rates(eq, (.56, .56), p), 0, atol=1e-10)
        with self.assertRaises(ValueError):
            mixed.Parameters(gamma=-1)
        with self.assertRaises(ValueError):
            mixed.simulate(p, inputs, state[:4], 10)

    def test_grid(self):
        self.assertIsNone(tail(np.ones(500), .2))
        self.assertAlmostEqual(tail(np.sin(np.arange(1000)*2*np.pi/100), .2), 20)
        rows = table("grid")
        self.assertEqual(len(rows), 13*13*3)
        for j in range(0, len(rows), 3):
            group = rows[j:j+3]
            self.assertEqual(tuple(float(r["drive"]) for r in group), m.DRIVES)
            for r in group:
                self.assertEqual(bool(r["period"]), r["confirmed"] == "True")
                if r["period"]:
                    self.assertAlmostEqual(float(r["period"])*float(r["rate"]), 200)
            trend = group[0]["trend"]
            if not all(r["period"] for r in group):
                self.assertEqual(trend, "unconfirmed")
            elif trend in ("faster", "slower"):
                for key in ("fine", "coarse"):
                    delta = np.diff([float(r[key]) for r in group])
                    self.assertTrue(np.all(delta < 0) if trend == "faster" else np.all(delta > 0))

    def test_controls_and_matching(self):
        controls = table("controls")
        self.assertEqual(Counter(r["state"] for r in controls), {"WTA": 3, "OSC": 1})
        point = next(r for r in table("grid") if
                     (float(r["g"]), float(r["gamma"]), float(r["drive"])) == (.1, .15, .56))
        self.assertLess(abs(float(controls[-1]["period"])-float(point["period"])), .02)
        bases = table("matched")
        self.assertEqual({r["model"] for r in bases}, set(m.CASES)-{"inhibition"})
        for b in bases:
            self.assertEqual(b["drive"], b["varied"])
            self.assertTrue(float(b["left"]) < float(b["drive"]) < float(b["right"]))
            self.assertAlmostEqual(float(b["period"]), 300, places=4)
            self.assertAlmostEqual(float(b["dom_a"]), 150, places=4)

    def test_errors_and_missing_predictions(self):
        for s in table("summary"):
            contrast = s["task"] == "contrast"
            rows = table(s["task"])
            part = [r for r in rows if (r["step"] == s["step"] and float(r["contrast"]) < 1
                                        if contrast else float(r["fraction"]) > 0)]
            own = [r for r in part if r["model"] == s["model"]]
            self.assertEqual(len(own), int(s["expected"]))
            errors = [100*abs(float(r["predicted"])-float(r["human"])) for r in own if r["predicted"]]
            self.assertEqual(len(errors), int(s["observed"]))
            if len(own) == len(errors):
                self.assertAlmostEqual(np.mean(errors), float(s["mae_pp"]))
            else:
                self.assertFalse(s["mae_pp"])
            if contrast:
                drop = {r["contrast"] for r in part if not r["predicted"]}
                shared = [float(r["error_pp"]) for r in own if r["contrast"] not in drop]
                self.assertEqual(len(shared), int(s["shared_n"]))
                if shared:
                    self.assertAlmostEqual(np.mean(shared), float(s["shared_mae_pp"]))
        for r in table("withdrawal"):
            self.assertEqual(r["status"], "switch_observed")
            self.assertLess(float(r["solver_diff_pp"]), 1e-4)
            self.assertAlmostEqual(float(r["gap_s"]), 1.5*float(r["fraction"]))
            self.assertAlmostEqual(float(r["remaining_s"]), float(r["predicted"])*1.5)

    @unittest.skipUnless(shutil.which("node"), "Node.js is optional for the offline simulator check")
    def test_demo(self):
        script = """
        const {step,presets,simulate}=require('./demo/model');
        const p={...presets.normal,...presets.mixed};
        const trajectory=simulate(p);
        const a=simulate({...p,g:0}), b=simulate({...p,gamma:0});
        const gap=simulate({...presets.normal,...presets.gap});
        console.log(JSON.stringify([step([.62,.17,.44,.34,.85,.96],.6,.5,p),trajectory.period,
          a.period,b.period,gap.trace[gap.start][8],gap.trace[gap.end][8]]));
        """
        data = subprocess.check_output(["node", "-e", script], cwd=ROOT, text=True)
        step, period, a, b, off, restored = json.loads(data)
        state = np.array([.62, .17, .44, .34, .85, .96])
        np.testing.assert_allclose(step, state+.1*mixed.rates(state, (.6, .5), m.params("mixed")))
        self.assertLess(abs(period-float(table("controls")[-1]["period"])/100), .01)
        self.assertEqual((a, b, off, restored), (None, None, 0, 1.06))
