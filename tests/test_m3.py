"""M3 的噪声档位、步长复核和重画旧结果。"""

import unittest
from unittest.mock import patch

from matplotlib.figure import Figure

from experiments import m3_noise_and_adaptation as m3
from experiments.common import results_dir


class NoiseTests(unittest.TestCase):
    def test_three_noise_levels(self):
        levels = (.03, .15, .08)
        baselines = [{"g": .3, "state": "WTA"}]
        with patch.object(m3, "NOISE_LEVELS", levels):
            jobs = m3.precision_jobs(baselines)
        self.assertEqual(jobs, [(.3, .15, seed) for seed in m3.SEEDS[:3]])

        # 没有完整主导段的条件也要显示在图例里。
        with patch.object(Figure, "savefig", autospec=True) as save:
            m3.plot_distributions([], baselines, levels, results_dir("m3"))
        axis = save.call_args.args[0].axes[0]
        self.assertEqual(len(axis.get_legend_handles_labels()[1]), len(levels))

    def test_redraw_uses_saved_noise_and_seed(self):
        data = results_dir("m3") / "data"
        config = m3.saved_settings(data)
        with (patch.multiple(m3, NOISE_LEVELS=(.99,), SEEDS=(999,), DRIVE=0),
              patch.object(m3, "ou_noise", wraps=m3.ou_noise) as noise,
              patch.object(m3, "plot_examples"),
              patch.object(m3, "plot_distributions") as distribution):
            m3.redraw_figures(data, None)
        expected = {(config["seeds"][0], sigma) for sigma in config["sigmas"]}
        self.assertEqual({call.args[:2] for call in noise.call_args_list}, expected)
        self.assertEqual(distribution.call_args.args[2], config["sigmas"])

    def test_mismatched_seed_is_rejected(self):
        data = results_dir("m3") / "data"
        config = m3.saved_settings(data)
        config["seeds"] = [-1]
        with patch.object(m3.json, "loads", return_value=config):
            with self.assertRaisesRegex(ValueError, "per_seed.csv"):
                m3.saved_settings(data)
