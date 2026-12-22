"""M6 讲解图。仅使用补充仿真的四分位表，可独立重绘。"""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt

from experiments.common import results_dir
from rivalry.io import read_csv
from .style import BLUE, ORANGE, DARK


def draw(folder):
    rows = read_csv(folder / "quartiles.csv")
    strengths = sorted({float(r["g"]) for r in rows})
    fig, axes = plt.subplots(len(strengths), 2, figsize=(10, 6.7), squeeze=False, layout="constrained")
    for i, g in enumerate(strengths):
        left, right = axes[i]
        group = sorted((r for r in rows if float(r["g"]) == g), key=lambda r: int(r["quartile"]))
        x = range(4)
        for ax, columns, labels, colors, ylabel in [
            (left, ("a_old", "a_new"), ("刚结束主导的一侧", "刚开始主导的一侧"),
             (ORANGE, BLUE), "切换时的适应量"),
            (right, ("original", "reset_both"), ("保留原来的适应量", "两侧分别换成均值"),
             ("#117365", "#6b6d87"), "下一段的平均时长（秒）"),
        ]:
            for j, (col, label, color) in enumerate(zip(columns, labels, colors)):
                y = [float(r[col]) for r in group]
                ax.plot(x, y, marker="os"[j], color=color, lw=2.2, ms=6,
                        linestyle=("--" if j and ax is right else "-"), label=label)
                for k in (0, 3):
                    dy = 10 if y[k] > float(group[k][columns[1-j]]) else -17
                    ax.annotate(f"{y[k]:.2f}", (k, y[k]), xytext=(0, dy), textcoords="offset points",
                                ha="center", fontsize=10, color=color, weight="bold")
            ax.set_ylabel(ylabel)
            ax.set_xticks(x, [f"{float(r['current_s']):.2f}" for r in group])
            ax.set_xlabel("上一段的平均时长（秒，按四分位分组）")
            ax.grid(axis="y", alpha=.15)
            ax.margins(x=.12, y=.28)
            if i == 0:
                ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, ncol=2, fontsize=10)
        left.set_ylim(.02, .97)
        left.text(.5, .94, f"适应强度 g = {g:.2f}", color=DARK, ha="center", va="top", transform=left.transAxes)
    fig.suptitle("上一段持续越久，换手时两侧的适应差距越大", fontsize=15, weight="bold", color=DARK)
    fig.savefig(folder / "switch_replay.png", dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=results_dir("m6") / "replay",
                        help="包含 quartiles.csv 的目录，图也写到这里")
    draw(parser.parse_args().out)
