"""修改扫描步距或匹配周期后，核验输入与图注是否仍对应实际数据。"""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments import m1_model_reproduction as m1, m4_model_comparison as m4
from experiments.common import results_dir, settings
from rivalry.io import read_csv


class ScanTests(unittest.TestCase):
    def test_invalid_grid(self):
        for bounds in ((0, 2000, 0), (0, 2000, -1), (100, 0, 10), (0, 2000, 0.01)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                m1.sample_grid(bounds)

    def test_off_grid_check_does_not_change_sweep(self):
        # 步距 0.02 时网格包含 0.90，缺少 0.85。用短轨迹检查补算流程。
        config = settings()
        config.update(verify_i={"0.9": [.85, .90]}, duration_tau=[1], analysis_tau=.6)
        sweep = [m1.run_point(m1.make_job(config, "coarse", .9, .90))]
        with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as executor:
            output = Path(tmp)
            (output / "data").mkdir()
            checks = m1.verify_precision(executor, config, output, sweep)
            runs = read_csv(output / "data" / "precision_runs.csv")
        self.assertEqual([r["i1"] for r in sweep], [.90])
        self.assertEqual([r["i"] for r in checks], [.85, .90])
        extra = [r for r in runs if r["suite"] == "precision_base"]
        self.assertEqual([float(r["i1"]) for r in extra], [.85])
        self.assertEqual(float(extra[0]["rtol"]), config["solver"]["rtol"])


class RedrawTests(unittest.TestCase):
    def test_period_comes_from_saved_run(self):
        directory = results_dir("m4")
        saved = json.loads((directory / "summary.json").read_text(encoding="utf-8"))["target_period"]
        with (patch.object(m4, "TARGET_PERIOD", saved + 20),
              patch.object(m4, "comparison_plot"),
              patch.object(m4, "bias_plot") as bias,
              patch.object(m4, "plot_relative_states") as states):
            m4.redraw_figures(directory / "data", None)
        self.assertEqual([call.args[2] for call in bias.call_args_list], [saved, saved])
        periods = {float(row["target_period"]) for row in states.call_args.args[0]}
        self.assertIn(saved, periods)
        self.assertNotIn(saved + 20, periods)
