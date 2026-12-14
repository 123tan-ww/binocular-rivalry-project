"""M4 的等强输入、绝对偏置和等比例偏置对照图。"""

from itertools import groupby

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from .style import BLUE, DARK, MODEL_NAMES, ORANGE


def plot_relative_states(rows, output):
    labels = {"OSC": "交替", "ASYM_STEADY": "单侧持续占优", "UNRESOLVED": "未定"}
    colors = ["#b7ded6", "#eac6ae", "#d8dce5"]
    index = {label: i for i, label in enumerate(labels)}
    targets = sorted({float(r["target_period"]) for r in rows})
    plotted = [(target, name) for target in targets for name in MODEL_NAMES]
    positive = {(float(r["target_period"]), r["model"], float(r["relative_bias"])): r["state"]
                for r in rows if float(r["relative_bias"]) >= 0}
    biases = sorted({bias for _, _, bias in positive})
    grid = [[index[positive[target, name, bias]] for bias in biases] for target, name in plotted]
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    ax.imshow(grid, cmap=ListedColormap(colors), vmin=-.5, vmax=2.5, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(biases)), [f"{r:.2%}" for r in biases])
    ax.set_yticks(range(len(plotted)), [f"T = {target:g}   {MODEL_NAMES[name]}" for target, name in plotted])
    ax.set(xlabel="单侧输入增减比例", title="不同基线周期下，增加输入偏置后的状态")
    ax.set_xticks(np.arange(-.5, len(biases)), minor=True)
    ax.grid(which="minor", axis="x", color="white", lw=1.2)
    for y in np.arange(1.5, len(plotted), 2):
        ax.axhline(y, color="white", lw=3)
    ax.tick_params(length=0, which="both")
    legend = [Patch(facecolor=colors[i], label=label) for i, label in enumerate(labels.values())
              if any(i in row for row in grid)]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3, frameon=False)
    fig.savefig(output / "relative_period_sensitivity.png", dpi=170)
    plt.close(fig)


def comparison_plot(adapt, depress, checks, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    cases = [(adapt, "Adaptation-LC", "β = 1.10，θ = 0.20，τ = 100", BLUE),
             (depress, "Depression-LC", "β = 0.60，θ = 0.10，τ = 150", ORANGE)]
    for ax, (sweep, name, parameters, color) in zip(axes, cases):
        marked = set()
        for state, group in groupby(sweep, key=lambda row: row["state"]):
            points = list(group)
            x = [float(r["i"]) for r in points]
            if state == "OSC":
                ax.plot(x, [float(r["period"]) for r in points], ".-", color=color, ms=3)
            elif state == "WTA":
                ax.plot(x, np.full(len(x), .04), "s", color=color, ms=3,
                        transform=ax.get_xaxis_transform(), label=None if state in marked else "赢家通吃")
            elif state == "UNRESOLVED":
                ax.scatter(x, np.full(len(x), .015), color=DARK, marker="x", s=12,
                           transform=ax.get_xaxis_transform(), label=None if state in marked else "未定")
            marked.add(state)
        if name == "Depression-LC":
            ax.scatter([float(r["i"]) for r in checks], [float(r["figure_period"]) for r in checks],
                       marker="s", facecolors="none", edgecolors=DARK, s=30, label="原文图 4A 估读值")
        ax.set(title=f"{MODEL_NAMES[name]}\n{parameters}", xlabel="两侧共同输入 I", ylim=(0, None))
        ax.grid(alpha=.2)
        ax.legend(loc="upper center", frameon=False, fontsize=9)
    axes[0].set_ylabel("完整周期（模型时间单位）")
    fig.savefig(output / "models_equal_drive.png", dpi=170)
    plt.close(fig)


def bias_plot(rows, output, target_period, *, relative):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.25), layout="constrained")
    key = "relative_bias" if relative else "bias"
    scale = 100 if relative else 1
    for index, (name, color) in enumerate(zip(MODEL_NAMES, (BLUE, ORANGE))):
        series = sorted((r for r in rows if r["model"] == name), key=lambda r: float(r[key]))
        x = [scale * float(r[key]) for r in series]
        contrast = [float(r["dominance_contrast"] or np.nan) for r in series]
        periods = [float(r["period"] or np.nan) for r in series]
        axes[0].plot(x, contrast, ".-", color=color, label=MODEL_NAMES[name])
        axes[1].plot(x, periods, ".-", color=color)
        for state, marker, label in (("ASYM_STEADY", "x", "单侧持续占优"), ("UNRESOLVED", "+", "未定")):
            marked = [scale * float(r[key]) for r in series if r["state"] == state]
            if marked:
                axes[0].plot(marked, [.025 + .035 * index] * len(marked), marker, color=color,
                             transform=axes[0].get_xaxis_transform(), label=f"{MODEL_NAMES[name]} · {label}")
    axes[0].axhline(0, color=DARK, ls=":", lw=1)
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo - .18 * (hi - lo), hi)
    axes[0].axhspan(axes[0].get_ylim()[0], lo, color="#e5e8ed", alpha=.44, zorder=0)
    axes[0].set_ylabel("（A 主导时长 − B 主导时长）/ 两者之和")
    axes[1].set_ylabel("完整周期（模型时间单位）")
    limit = 1.06 * scale * max(abs(float(r[key])) for r in rows)
    for ax in axes:
        ax.set_xlabel("A 增、B 减的比例（%）" if relative else "偏置 δ（A 增加 δ，B 减少 δ）")
        ax.set_xticks((-2, -1, 0, 1, 2) if relative else (-.02, -.01, 0, .01, .02))
        ax.set_xlim(-limit, limit)
        ax.grid(alpha=.2)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle(f"两侧输入失衡前的完整周期均为 {target_period} 个模型时间单位")
    filename = "matched_period_relative_bias.png" if relative else "matched_period_bias.png"
    fig.savefig(output / filename, dpi=170)
    plt.close(fig)
