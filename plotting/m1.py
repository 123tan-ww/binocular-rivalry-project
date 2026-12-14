"""用 M1 的轨迹和参数扫描结果绘制代表状态、周期曲线。"""

import json
from itertools import groupby

import matplotlib.pyplot as plt
import numpy as np

from rivalry.io import read_csv
from rivalry.models.adaptation import Parameters, hopf_reference
from .style import BLUE, ORANGE


COLORS = {0.41: "#28786a", 0.9: ORANGE, 1.1: BLUE}
STATE_LABELS = {
    "SIM_LOW": "低共同活动", "SIM_HIGH": "高共同活动", "WTA": "一侧持续占优",
    "OSC": "持续交替", "SIM_MID": "中等共同活动", "UNRESOLVED": "未确定", "FAILED": "求解失败",
}


def plot_examples(data_dir, figures_dir):
    traces = np.loadtxt(data_dir / "example_trajectories.csv", delimiter=",", skiprows=1)
    rows = [row for row in read_csv(data_dir / "examples.csv") if row["suite"] == "example"]
    events = []
    if any(row["state"] == "OSC" for row in rows):
        events = read_csv(data_dir / "example_switches.csv")
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 9), layout="constrained")
    fig.suptitle(r"神经适应模型的五组代表轨迹（互抑强度 $\beta=1.1$）", fontsize=15)
    for row, (fast, slow) in zip(rows, axes):
        drive = float(row["i1"])
        trace = traces[traces[:, 0] == drive]
        # 交替状态显示稳定后的最后两轮，其余状态显示初期怎样趋于稳定。
        start, end = 0, 500
        if row["state"] == "OSC":
            end = trace[-1, 3]
            start = end - 2 * float(row["period"])
            for event in events:
                crossing = float(event["time"])
                if float(event["i"]) == drive and start <= crossing <= end:
                    for axis in (fast, slow):
                        axis.axvline(crossing - start, color="#b3beca", lw=.7, ls=":")
        shown = trace[(trace[:, 3] >= start) & (trace[:, 3] <= end)]
        for side, (label, color) in enumerate((("群体 A", BLUE), ("群体 B", ORANGE))):
            fast.plot(shown[:, 3] - start, shown[:, 4 + side], color=color, lw=1.6, label=label)
            slow.plot(shown[:, 3] - start, shown[:, 6 + side], color=color, lw=1.6)
        state = STATE_LABELS[row["state"]]
        if row["state"] == "OSC":
            state = {"D": "释放", "B": "逃逸"}.get(row["curtu_panel"], state)
        fast.set_ylabel(f"I = {drive:.2f}\n{state}")
        for axis in (fast, slow):
            axis.set(ylim=(-.025, 1.025), yticks=(0, .5, 1))
            axis.grid(axis="y", alpha=.2)
    axes[0, 0].set_title("群体活动")
    axes[0, 1].set_title("适应程度")
    axes[0, 0].legend(loc="upper right", ncols=2, frameon=False, fontsize=9)
    for axis in axes[-1]:
        axis.set_xlabel("自图中起点经过的时间（模型单位）")
    fig.savefig(figures_dir / "five_trajectories.png", dpi=170)
    plt.close(fig)


def plot_sweep(sweep, markers, config, figures_dir):
    fig, (ax, weak) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.8, 1]},
                                  layout="constrained")
    fig.suptitle("神经适应模型的交替周期（复现 Shpiro 等，2007，图 5B）", fontsize=16)
    for beta, points in groupby(sweep, key=lambda row: row["beta"]):
        color = COLORS[beta]
        shown_label = False
        for state, group in groupby(points, key=lambda row: row["state"]):
            section = list(group)
            x = [row["i1"] for row in section]
            if state == "WTA":
                ax.plot(x, [13] * len(x), color=color, lw=3, marker="|", ms=4,
                        label="一侧持续占优（状态标记）")
            elif state == "UNRESOLVED":
                ax.scatter(x, [4] * len(x), color=color, marker="x", s=12)
            elif state == "OSC":
                y = [row["period"] for row in section]
                targets = (ax, weak) if beta == .41 else (ax,)
                label = None if shown_label else rf"$\beta={beta:g}$"
                for target in targets:
                    target.plot(x, y, color=color, marker=".", ms=2, lw=1.65, label=label)
                shown_label = True

    for beta in config["slice_beta"]:
        values = [m for m in markers if m["beta"] == beta]
        ax.scatter([m["i"] for m in values], [m["figure_period"] for m in values], s=26,
                   marker={.41: "o", .9: "^", 1.1: "s"}[beta], facecolors="none",
                   edgecolors=COLORS[beta], zorder=5)
    longest = max((r["period"] for r in sweep if r["state"] == "OSC"), default=600)
    ax.set(xlim=(0, 2), ylim=(0, longest * 1.14), title="两侧输入增强时的周期变化",
           xlabel=r"共同输入 $I_1=I_2$", ylabel="完整周期 T（模型单位）")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.text(.01, .97, "空心点为论文图中估读值", transform=ax.transAxes, va="top", fontsize=8)
    ax.text(.01, .92, "横轴附近的叉号为未确定状态的输入点", transform=ax.transAxes, va="top", fontsize=8)
    low, high, period = hopf_reference(Parameters(.41, **config["model"]))
    weak.axvline(low, color="#9aa5b1", lw=1, ls="--")
    weak.axvline(high, color="#9aa5b1", lw=1, ls="--", label="局部 Hopf 分岔位置")
    weak.axhline(period, color="#9aa5b1", lw=.75, ls=":")
    weak.set(xlim=(.565, .745), title=r"弱互抑区放大， $\beta=0.41$",
             xlabel=r"共同输入 $I_1=I_2$", ylabel="完整周期 T（模型单位）")
    weak.legend(loc="lower center", frameon=False, fontsize=8)
    for target in (ax, weak):
        target.grid(alpha=.18)
    fig.savefig(figures_dir / "figure5b_reproduction.png", dpi=170)
    plt.close(fig)


def redraw_figures(data_dir, figures_dir):
    """根据已保存的轨迹、扫描和运行配置重画两张图。"""
    plot_examples(data_dir, figures_dir)
    if not (data_dir / "sweep.csv").exists():
        return
    metadata = json.loads((data_dir.parent / "run_metadata.json").read_text(encoding="utf-8"))
    sweep = read_csv(data_dir / "sweep.csv")
    markers = read_csv(data_dir / "figure5b_comparison.csv")
    for row in sweep:
        row["beta"] = float(row["beta"])
        row["i1"] = float(row["i1"])
        if row["state"] == "OSC":
            row["period"] = float(row["period"])
    for row in markers:
        for key in ("beta", "i", "figure_period"):
            row[key] = float(row[key])
    plot_sweep(sweep, markers, metadata["config"], figures_dir)
