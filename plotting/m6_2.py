"""M6.2：在整条留出的噪声轨迹上评估预测误差。"""

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from rivalry.io import read_csv
from .style import BLUE, ORANGE, DARK


LABELS = {
    "mean": "训练均值", "prev": "上一段时长 T", "s": "适应总量 S", "d": "适应差值 D",
    "d_prev": "D + T", "activity": "适应与活动", "state": "完整状态", "state_prev": "完整状态 + T",
}


def finish(fig, folder, name):
    fig.savefig(folder / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_scores(rows, strengths, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.0), layout="constrained")
    for ax, g in zip(axes, strengths):
        data = {r["model"]: float(r["rmse_s"]) for r in rows
                if float(r["g"]) == g and r["degree"] == "1"}
        y = np.arange(len(LABELS))[::-1]
        values = np.array([data[k] for k in LABELS])
        colors = [ORANGE if k.endswith("prev") else BLUE for k in LABELS]
        ax.axvline(data["mean"], color="#96a5aa", ls="--", lw=1.4)
        ax.hlines(y, values, data["mean"], colors=colors, alpha=.4, lw=3)
        ax.scatter(values, y, color=colors, zorder=3, s=48)
        for x, j in zip(values, y):
            ax.annotate(f"{x:.4f}", (x, j), xytext=(8, 0), textcoords="offset points",
                        va="center", color=DARK)
        ax.set_yticks(y, list(LABELS.values()))
        ax.set_xlim(min(values)-.1*np.ptp(values), max(values)+.35*np.ptp(values))
        ax.grid(axis="y", alpha=.10)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"适应强度 g = {g:.2f}", color=DARK)
        ax.set_xlabel("平均 RMSE（秒，越靠左越准）")
    fig.suptitle("用哪些信息能预测下一段？    |    橙色含上一段时长，虚线为训练均值基准", color=DARK, fontsize=14)
    finish(fig, out, "test_errors.png")


def plot_gains(rows, strengths, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), layout="constrained", sharex=True)
    steps = [("d", "d_prev", "已知 D"), ("state", "state_prev", "已知完整状态")]
    for ax, g in zip(axes, strengths):
        data = {(r["degree"], r["before"], r["after"]): r for r in rows if float(r["g"]) == g}
        ax.axvline(0, color="#738287", ls="--", lw=1.3)
        for degree, label, color, offset in [("1", "线性", BLUE, .15), ("2", "二次", ORANGE, -.15)]:
            for j, (before, after, name) in enumerate(steps):
                row = data[degree, before, after]
                x, lo, hi = (float(row[k]) for k in ("gain_ms", "lo_ms", "hi_ms"))
                y = 1-j+offset
                ax.plot([lo, hi], [y, y], color=color, lw=2)
                ax.scatter(x, y, color=color, label=label if not j else None, s=44, zorder=3)
                ax.annotate(f"{x:+.2f}", (x, y), xytext=(0, 7), textcoords="offset points",
                            ha="center", color=color)
        ax.set_yticks([1, 0], [s[2] for s in steps])
        ax.set_ylim(-.39, 1.48)
        ax.set_title(f"适应强度 g = {g:.2f}", color=DARK)
        ax.set_xlabel("加入 T 后的 RMSE 降幅（毫秒，正值表示改善）")
        ax.grid(axis="x", alpha=.12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("上一段时长 T 还能帮多少忙？    |    圆点为均值，横线为配对 95% 区间",
                 color=DARK, fontsize=14)
    finish(fig, out, "history_gain.png")


def plot_spread(events, predictions, strengths, out):
    """按测试事件的 D 十等分，展示条件均值与单次时长的离散程度。"""
    observations = defaultdict(list)
    tests = (r for r in events if r["split"] == "test")
    for row, pred in zip(tests, predictions, strict=True):
        if any(row[k] != pred[k] for k in ("g", "sigma", "seed", "episode", "next_s")):
            raise ValueError("交接和预测表未逐行对齐")
        observations[float(row["g"])].append((float(row["d"]), float(row["next_s"]), float(pred["p1_d"])))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained")
    for ax, g in zip(axes, strengths):
        bins = np.array_split(np.array(sorted(observations[g])), 10)
        d, observed, forecast = np.array([part.mean(axis=0) for part in bins]).T
        lo, hi = np.array([np.quantile(part[:, 1], [.1, .9]) for part in bins]).T
        ax.fill_between(d, lo, hi, color=BLUE, alpha=.13, label="组内实际时长第 10～90 百分位")
        ax.plot(d, forecast, color=ORANGE, lw=2.3, label="只用 D 的线性预测均值")
        ax.scatter(d, observed, color=BLUE, s=42, edgecolors="white", zorder=3, label="实际均值")
        ax.set(xlabel="交接时的适应差值 D（组均值）", ylabel="下一段时长（秒）", ylim=(0, None))
        ax.set_title(f"适应强度 g = {g:.2f}", color=DARK)
        ax.grid(axis="y", alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("差值越大，下一段平均越长，同组时长仍然分散    |    测试交接按 D 分成十组",
                 color=DARK, fontsize=14)
    finish(fig, out, "duration_spread.png")


def redraw_figures(data_dir, figures_dir):
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary = read_csv(data_dir / "summary.csv")
    strengths = sorted({float(r["g"]) for r in summary})
    plot_scores(summary, strengths, figures_dir)
    plot_gains(read_csv(data_dir / "contrasts.csv"), strengths, figures_dir)
    plot_spread(read_csv(data_dir / "switches.csv"), read_csv(data_dir / "predictions.csv"),
                strengths, figures_dir)
