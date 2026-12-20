"""实验共用的路径、输入配置和命令行选项。"""

import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = (0.6, 0.4, 0.5, 0.5)
RESULT_DIRS = {
    "m1": "m1_model_reproduction",
    "m2": "m2_switching_mechanisms",
    "m3": "m3_noise_and_adaptation",
    "m4": "m4_model_comparison",
    "m5": "m5_levelt_laws",
    "m6": "m6_serial_correlation",
    "m6_1": "m6_1_adaptation_components",
    "m6_2": "m6_2_switch_prediction",
    "m6_3": "m6_3_adaptation_scaling",
    "m6_4": "m6_4_closed_loop",
    "m6_5": "m6_5_persistence",
    "m6_6": "m6_6_center_sensitivity",
    "m7": "m7_noisy_withdrawal",
    "m8": "m8_mixed_feedback",
    "psychophysics": "human_data_comparison",
}


def results_dir(module):
    """返回仓库内的参考结果目录。单项复核的 --out 只决定写到哪里。"""
    return ROOT / "results" / RESULT_DIRS[module]


def settings():
    return json.loads((ROOT / "configs" / "m1.json").read_text(encoding="utf-8"))


def options(module, *, parallel=False):
    parser = ArgumentParser()
    default = results_dir(module)
    parser.add_argument("--out", type=Path, default=default,
                        help=f"输出目录，默认 {default.relative_to(ROOT).as_posix()}。上游数据仍从仓库读取。")
    if parallel:
        parser.add_argument("--workers", type=int, default=4, help="并行进程数，默认 4。")
    args = parser.parse_args()
    if parallel and args.workers < 1:
        parser.error("--workers 必须为正整数")
    for folder in ("data", "figures"):
        (args.out / folder).mkdir(parents=True, exist_ok=True)
    return args


def state_counts(rows):
    return dict(Counter(row["state"] for row in rows))
