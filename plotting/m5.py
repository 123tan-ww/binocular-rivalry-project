"""标出双侧输入增强时，交替变快、变慢和几乎不变的区间。"""

from itertools import groupby

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .style import DARK, ORANGE


COLORS = {"faster": "#317b71", "slower": ORANGE, "near_flat": DARK}


def plot_rates(table, intervals, output):
    betas = sorted({float(row["beta"]) for row in table})
    fig, axes = plt.subplots(1, len(betas), figsize=(10, 4.2), sharey=True,
                             squeeze=False, layout="constrained")
    for ax, beta in zip(axes[0], betas):
        subset = [r for r in table if float(r["beta"]) == beta]
        for state, points in groupby(subset, key=lambda row: row["state"]):
            if state == "WTA":
                inputs = [float(p["i"]) for p in points]
                ax.axvspan(min(inputs), max(inputs), color="#dddfe2", alpha=.8)
        for interval in intervals:
            if float(interval["beta"]) != beta:
                continue
            start, end = float(interval["i_start"]), float(interval["i_end"])
            points = [p for p in subset if p["state"] == "OSC" and start <= float(p["i"]) <= end]
            ax.plot([float(p["i"]) for p in points], [float(p["switches_per_unit"]) for p in points],
                    color=COLORS[interval["trend"]], lw=2)
        ax.set(xlim=(0, 2), ylim=(0, None), xlabel="两侧共同输入 I", title=f"互抑强度 β = {beta:g}")
        ax.grid(alpha=.18)
    axes[0, 0].set_ylabel("每个模型时间单位的切换次数")
    legend = [Line2D([0], [0], color=COLORS[key], lw=2, label=label)
              for key, label in (("faster", "切换加快"), ("slower", "切换减慢"), ("near_flat", "近似不变"))
              if any(row["trend"] == key for row in intervals)]
    legend.append(Patch(color="#dddfe2", label="赢家通吃"))
    fig.legend(handles=legend, loc="outside upper center", ncols=4, frameon=False)
    fig.savefig(output / "levelt_iv_switch_rates.png", dpi=170)
    plt.close(fig)
