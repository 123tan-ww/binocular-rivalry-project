"""M6.1 回放和等幅扰动对照。所有点都来自保存的逐种子结果。"""

import matplotlib.pyplot as plt
import numpy as np

from rivalry.io import read_csv
from .style import BLUE, DARK, ORANGE


ARMS = ("original", "fix_d", "fix_s", "fix_both")
LABELS = ("保留原状态", "只固定差值 D", "只固定总量 S", "两者都固定")


def finish(fig, folder, name):
    fig.savefig(folder / name, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_correlations(rows, strengths, out):
    fig, axes = plt.subplots(1, len(strengths), figsize=(10.6, 4.8), sharex=True, layout="constrained")
    for g, ax in zip(strengths, axes):
        ax.axvline(0, color="#75818a", lw=1)
        for j, (cohort, color, label) in enumerate([("m3", BLUE, "原种子"), ("new", ORANGE, "新种子")]):
            runs = [r for r in rows if float(r["g"]) == g and r["cohort"] == cohort]
            for i, arm in enumerate(ARMS):
                y = 3-i + (.145 if j == 0 else -.145)
                x = np.array([float(r["r_"+arm]) for r in runs])
                ax.scatter(x, np.full(len(x), y), color=color, s=24, alpha=.32, edgecolors="none")
                ax.scatter(x.mean(), y, marker="D", s=62, color=color, edgecolors="white",
                           linewidths=.8, label=label if i == 0 else None)
                ax.text(.58, y, f"{x.mean():.3f}", color=color, ha="right", va="center", weight="bold")
        ax.set_yticks(range(3, -1, -1), LABELS)
        ax.set(xlim=(-.23, .60), ylim=(-.48, 3.52), xlabel="上一段时长与下一段时长的相关系数")
        ax.set_xticks(np.arange(-.2, .41, .1))
        ax.grid(axis="x", alpha=.14)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"适应强度 g = {g:.2f}", color=DARK, pad=7)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("四种交接状态下的相邻相关    |    淡点为各轨迹，菱形为均值", fontsize=14, color=DARK)
    finish(fig, out, "paired_correlations.png")


def plot_quartiles(rows, strengths, out):
    fig, axes = plt.subplots(1, len(strengths), figsize=(10.2, 4.5), layout="constrained")
    for ax, g in zip(axes, strengths):
        runs = [r for r in rows if r["cohort"] == "new" and float(r["g"]) == g]

        def means(field):
            return [np.mean([float(r[field]) for r in runs if int(r["quartile"]) == q])
                    for q in range(1, 5)]

        x = means("prev_s")
        for key, label, color, marker in (("fix_s", "只固定总量 S，保留差值", BLUE, "o-"),
                                          ("fix_d", "只固定差值 D，保留总量", ORANGE, "s--")):
            y = means(key)
            ax.plot(x, y, marker, lw=2.2, color=color, label=label, ms=6)
            for i in (0, -1):
                above = (key == "fix_s") == (i == -1)
                ax.annotate(f"{y[i]:.3f}", (x[i], y[i]), xytext=(0, 9 if above else -17),
                            textcoords="offset points", ha="center", fontsize=10, color=color, weight="bold")
        ax.set_xticks(x, [f"{v:.2f}" for v in x])
        ax.set_xlabel("上一段平均时长（秒，按四分位分组）")
        ax.set_ylabel("下一段平均时长（秒）")
        ax.set_title(f"适应强度 g = {g:.2f}", color=DARK)
        ax.margins(x=.11, y=.23)
        ax.grid(axis="y", alpha=.18)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("上一段更长时，下一段还会更长吗？    |    新种子复核", fontsize=14, color=DARK)
    finish(fig, out, "quartile_durations.png")


def plot_probes(rows, strengths, out):
    fig, axes = plt.subplots(1, len(strengths), figsize=(8.6, 4.3), sharey=True, layout="constrained")
    for ax, g in zip(axes, strengths):
        values = np.array([[float(r["probe_abs_d_s"]), float(r["probe_abs_s_s"])]
                           for r in rows if float(r["g"]) == g and r["cohort"] == "new"]) * 1000
        ax.plot([0, 1], values.T, "o-", color="#9daeb9", alpha=.7, lw=1, ms=3)
        means = values.mean(axis=0)
        ax.plot([0, 1], means, "o-", color="#0c716a", lw=2.6, ms=7)
        for i, y in enumerate(means):
            ax.annotate(f"{y:.2f}", (i, y), xytext=(-10 if i == 0 else 10, 0),
                        textcoords="offset points", va="center", ha="right" if i == 0 else "left",
                        color="#0c716a", weight="bold", fontsize=11)
        ax.set_title(f"适应强度 g = {g:.2f}", color=DARK)
        ax.set_xticks([0, 1], ["差值 D ± 0.01", "总量 S ± 0.01"])
        ax.set_xlim(-.36, 1.36)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.16)
    axes[0].set_ylabel("正负扰动间的时长绝对差均值（毫秒）")
    fig.suptitle("等幅扰动对照    |    灰线为新种子，绿线为均值", fontsize=14, color=DARK)
    finish(fig, out, "equal_probes.png")


def redraw_figures(data_dir, figures_dir):
    figures_dir.mkdir(parents=True, exist_ok=True)
    rows = read_csv(data_dir / "by_seed.csv")
    strengths = sorted({float(r["g"]) for r in rows})
    plot_correlations(rows, strengths, figures_dir)
    plot_quartiles(read_csv(data_dir / "quartiles.csv"), strengths, figures_dir)
    plot_probes(rows, strengths, figures_dir)
