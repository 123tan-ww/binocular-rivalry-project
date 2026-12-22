"""按已保存的结果重绘项目图片。M3 只需用原种子重建图中的示例轨迹。"""

from argparse import ArgumentParser
from pathlib import Path

from experiments.common import RESULT_DIRS, results_dir
from experiments import m3_noise_and_adaptation, m4_model_comparison, m5_levelt_laws
from . import human_comparison, m1, m2, m6, m6_1, m6_2, m6_3, m6_continuous, m7, m8, report_figures


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="按模块另存图片。省略时更新各模块的 figures/。")
    args = parser.parse_args()
    drawers = {
        "m1": m1.redraw_figures,
        "m2": m2.redraw_figures,
        "m3": m3_noise_and_adaptation.redraw_figures,
        "m4": m4_model_comparison.redraw_figures,
        "m5": m5_levelt_laws.redraw_figures,
        "m6": m6.redraw_figures,
        "m6_1": m6_1.redraw_figures,
        "m6_2": m6_2.redraw_figures,
        "m6_3": m6_3.redraw_figures,
        "m6_4": m6_continuous.redraw_closed,
        "m6_5": m6_continuous.redraw_persistence,
        "m6_6": m6_continuous.redraw_centers,
        "m7": m7.redraw_figures,
        "m8": m8.redraw_figures,
        "psychophysics": human_comparison.redraw_figures,
    }
    for key, draw in drawers.items():
        source = results_dir(key)
        output = source if args.out is None else args.out / RESULT_DIRS[key]
        figures = output / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        draw(source / "data", figures)
        if key == "m1":
            report_figures.dominance_cycle(figures)
        if key == "psychophysics":
            report_figures.stimulus_withdrawal(figures)
        print(figures)


if __name__ == "__main__":
    main()
