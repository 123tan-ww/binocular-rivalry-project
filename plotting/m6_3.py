"""M6.3：从已保存的逐档统计和示例轨迹重画图片。"""

import matplotlib.pyplot as plt
import numpy as np

from rivalry.io import read_csv
from .style import BLUE, ORANGE, DARK


GREEN = "#087b71"
GREY = "#667581"


def finish(fig, out, name):
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=3, frameon=False)
    fig.savefig(out / name, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def select(rows, g, cohort="new", sample="common"):
    return sorted([r for r in rows if float(r["g"]) == g and r["cohort"] == cohort
                   and r["sample"] == sample], key=lambda r: float(r["scale"]))


def plot_response(rows, strengths, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.9), layout="constrained", sharey=True)
    for ax, g in zip(axes, strengths):
        data = select(rows, g)
        scales, mean, low, high = np.array([[float(r[k]) for k in ("scale", "r", "r_lo", "r_hi")]
                                            for r in data]).T
        ax.axhline(0, color=GREY, lw=1, ls="--")
        ax.fill_between(scales, low, high, color=BLUE, alpha=.15, label="新种子均值的 95% 区间")
        ax.plot(scales, mean, "o-", color=BLUE, lw=2.4, ms=6, label="新种子（24 个）")
        old = select(rows, g, "m61")
        ax.plot(scales, [float(r["r"]) for r in old], ls="--", marker="s", mfc="white",
                mec=ORANGE, color=ORANGE, lw=1.4, ms=5, label="M6.1 种子（18 个）")
        for x, y in zip(scales, mean):
            ax.annotate(f"{y:.3f}", (x, y), xytext=(0, 13), textcoords="offset points",
                        ha="center", color=BLUE, weight="bold")
        ax.set_xticks(scales, ["−1\n反转", "0\n固定", "0.5\n减半", "1\n原样", "1.5\n放大"])
        ax.set(xlim=(-1.24, 1.77), ylim=(-.43, .57), xlabel="差值偏差的缩放系数 λ")
        ax.set_title(f"适应强度 g = {g:.2f}", color=DARK)
        ax.grid(axis="y", alpha=.12)
    axes[0].set_ylabel("上一段与回放下一段的平均相关系数")
    fig.suptitle("从负相关到正相关    |    五档均可精确实现的交接", fontsize=14, color=DARK)
    finish(fig, out, "dose_response.png")


def plot_quartiles(rows, strengths, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained")
    for ax, g in zip(axes, strengths):
        data = {float(r["scale"]): r for r in select(rows, g)}
        for k, label, color, style in [(1., "原样", BLUE, "o-"), (0., "固定", GREY, "s--"),
                                       (-1., "反转", ORANGE, "D-")]:
            y = [float(data[k][f"q{i}_s"]) for i in range(1, 5)]
            ax.plot(range(4), y, style, lw=2.2, color=color, label=label)
            for i in (0, 3):
                ax.annotate(f"{y[i]:.3f}", (i, y[i]), ha="right" if i == 0 else "left",
                            xytext=(-9 if i == 0 else 9, 0), va="center", textcoords="offset points",
                            color=color, weight="bold")
        ax.set_xticks(range(4), ["最短 25%", "第 2 组", "第 3 组", "最长 25%"])
        ax.set(xlabel="按上一段时长分组", ylabel="下一段平均时长（秒）", xlim=(-.75, 3.75))
        ax.margins(y=.14)
        ax.grid(axis="y", alpha=.14)
        ax.set_title(f"适应强度 g = {g:.2f}", color=DARK)
    fig.suptitle("上一段越长，下一段会怎样？    |    新种子的配对回放", fontsize=14, color=DARK)
    finish(fig, out, "quartile_reversal.png")


def plot_traces(rows, events, out):
    seed, g = rows[0]["seed"], rows[0]["g"]
    examples = {r["episode"]: r for r in events if r["seed"] == seed and r["g"] == g}
    episodes = sorted({r["episode"] for r in rows}, key=int)
    fig, axes = plt.subplots(2, 1, figsize=(10.1, 6.0), layout="constrained", sharex=True)
    for ax, episode in zip(axes, episodes, strict=True):
        event = examples[episode]
        sample = [r for r in rows if r["episode"] == episode]
        threshold = float(sample[-1]["advantage"])
        ax.axhline(threshold, color=GREY, ls="--", lw=1., label=f"结束阈值 {threshold:.2f}")
        for k, label, color in [(1., "原样", BLUE), (-1., "反转", ORANGE)]:
            path = [r for r in sample if float(r["scale"]) == k]
            t, y = np.array([[float(r["time_s"]), float(r["advantage"])] for r in path]).T
            ax.plot(t, y, color=color, label=label, lw=1.65)
            ax.scatter(t[-1], y[-1], color=color, s=40, zorder=3)
            ax.annotate(f"{t[-1]:.3f} 秒", (t[-1], y[-1]), xytext=(0, -9),
                        textcoords="offset points", ha="center", va="top", color=color, weight="bold")
        ax.set_title(f"交接 {episode}    上一段 {float(event['prev_s']):.3f} 秒    "
                     f"D 从 {float(event['d']):.3f} 变为 {float(event['d_reverse']):.3f}", loc="left",
                     color=DARK, fontsize=11)
        ax.set(ylabel="新侧活动 − 旧侧活动", ylim=(-.26, 1.08), yticks=[0, .5, 1])
        ax.grid(axis="x", alpha=.14)
    axes[-1].set_xlabel("自交接起经过的时间（秒）")
    fig.suptitle(f"同一交接沿用相同噪声，改变适应差值    |    g = {float(g):.2f}，种子 {seed}",
                 color=DARK, fontsize=14)
    finish(fig, out, "example_traces.png")


def redraw_figures(data_dir, figures_dir):
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary = read_csv(data_dir / "summary.csv")
    strengths = sorted({float(r["g"]) for r in summary})
    plot_response(summary, strengths, figures_dir)
    plot_quartiles(summary, strengths, figures_dir)
    plot_traces(read_csv(data_dir / "traces.csv"), read_csv(data_dir / "switches.csv"), figures_dir)
