"""组员下载仓库后应能读到关键结果，并在独立目录中复现 M1 五个条件。"""

import csv
import importlib
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote

from experiments.common import ROOT, results_dir


class ProjectTests(unittest.TestCase):
    def test_imports(self):
        for package in ("experiments", "plotting", "rivalry"):
            for path in (ROOT / package).rglob("*.py"):
                with self.subTest(file=path.name):
                    parts = path.relative_to(ROOT).with_suffix("").parts
                    importlib.import_module(".".join(parts))

    def test_m1_smoke(self):
        with TemporaryDirectory() as out:
            result = subprocess.run(
                [sys.executable, "-m", "experiments.m1_model_reproduction",
                 "--stage", "smoke", "--out", out],
                cwd=ROOT, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            checks = json.loads((Path(out) / "smoke_checks.json").read_text(encoding="utf-8"))
            self.assertTrue(checks["pass"], checks)
            self.assertTrue((Path(out) / "figures/five_trajectories.png").is_file())

    def test_result_tables(self):
        # 每个模块检查一张关键表。人体对照另查两次检验所用的表。
        tables = [
            ("m1", "sweep.csv", {"i1", "beta", "period", "state"}),
            ("m2", "state_grid.csv", {"suite", "beta", "state"}),
            ("m3", "summary_statistics.csv", {"g", "sigma", "cv", "n"}),
            ("m4", "matched_period_relative_bias.csv", {"model", "relative_bias", "state"}),
            ("m5", "trend_intervals.csv", {"i_start", "i_end", "trend"}),
            ("m6", "lag_summary.csv", {"detector", "lag", "seeds_used", "mean_r", "p_holm"}),
            ("m6_1", "summary.csv", {"cohort", "r_fix_d", "r_fix_s", "extra_drop_d"}),
            ("m6_2", "contrasts.csv", {"before", "after", "gain_ms", "lo_ms", "hi_ms"}),
            ("m6_3", "summary.csv", {"cohort", "sample", "scale", "r", "r_lo", "r_hi"}),
            ("m6_4", "summary.csv", {"scale", "segments", "r1", "clip_rate"}),
            ("m6_5", "summary.csv", {"scale", "block", "r1", "r5", "vs_first"}),
            ("m6_6", "summary.csv", {"factor", "scale", "r1", "mean_s"}),
            ("m7", "summary.csv", {"model", "protocol", "fraction", "cv", "normalized", "gain_pp"}),
            ("m8", "summary.csv", {"model", "task", "expected", "observed", "mae_pp", "shared_n"}),
            ("psychophysics", "stimulus_withdrawal.csv", {"model", "remaining_normalized"}),
            ("psychophysics", "restoration_speed.csv", {"ramp_fraction", "from_full_normalized"}),
            ("psychophysics", "readout_comparison.csv", {"exclusive_normalized", "human_counterphase"}),
        ]
        for module, name, required in tables:
            with self.subTest(table=name):
                with (results_dir(module) / "data" / name).open(encoding="utf-8", newline="") as f:
                    rows = csv.DictReader(f)
                    self.assertIsNotNone(next(rows, None), "缺少数据行")
                    self.assertFalse(required.difference(rows.fieldnames), "缺少指标列")

    def test_local_links(self):
        documents = [ROOT / "README.md", ROOT / "results/README.md", *(ROOT / "docs").rglob("*.md")]
        for page in documents:
            for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
                if link.startswith(("https://", "http://", "mailto:")):
                    continue
                with self.subTest(document=page.name, link=link):
                    name, _, anchor = unquote(link).partition("#")
                    target = page.parent / name if name else page
                    self.assertTrue(target.exists(), "找不到链接指向的文件或目录")
                    if anchor and target.suffix == ".md":
                        # 当前文档使用普通中文或英文标题，去掉标点并将空格换成连字符。
                        headings = re.findall(r"^#+ (.+)", target.read_text(encoding="utf-8"), re.M)
                        ids = {re.sub(r"[^\w -]", "", h.lower()).strip().replace(" ", "-")
                               for h in headings}
                        self.assertIn(anchor, ids, "找不到链接指向的小节")
