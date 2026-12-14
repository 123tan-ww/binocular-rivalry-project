"""M3 的活动轨迹和完整主导段的经验累积分布。"""

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from .style import BLUE, ORANGE


BASELINE_LABELS = {"WTA": "单侧占优", "OSC": "规则交替"}


def plot_examples(traces, baselines, noise_levels, output):
    columns = 1 + len(noise_levels)
    width = max(11.5, 3.8 * columns)
    fig, axes = plt.subplots(len(baselines), columns, figsize=(width, 6.9),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    for i, row in enumerate(baselines):
        g = row["g"]
        for j, sigma in enumerate((0, *noise_levels)):
            ax = axes[i, j]
            data = traces[g, sigma]
            ax.plot(data[:, 0], data[:, 1], color=BLUE, lw=1, label="群体 A")
            ax.plot(data[:, 0], data[:, 2], color=ORANGE, lw=1, label="群体 B")
            ax.grid(alpha=.16)
            ax.set_ylim(-.02, 1.02)
            if i == 0:
                ax.set_title(f"噪声标准差 σ = {sigma:g}")
            if j == 0:
                ax.set_ylabel(f"适应强度 g = {g:g}\n群体活动")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    fig.supxlabel("略去初始阶段后的时间（秒）")
    fig.savefig(output / "noise_examples.png", dpi=160)
    plt.close(fig)


def plot_distributions(episodes, baselines, noise_levels, output):
    durations = defaultdict(list)
    for row in episodes:
        if row["detector"] == "confirmed":
            durations[float(row["g"]), float(row["sigma"])].append(float(row["duration_seconds"]))
    fig, axes = plt.subplots(1, len(baselines), figsize=(11, 3.9), sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    colors = (BLUE, ORANGE) if len(noise_levels) <= 2 else plt.cm.viridis(np.linspace(.1, .9, len(noise_levels)))
    for ax, baseline in zip(axes, baselines):
        g = baseline["g"]
        for index, sigma in enumerate(noise_levels):
            color = colors[index]
            values = np.sort(durations[g, sigma])
            label = f"σ = {sigma:g}，{len(values)} 段"
            if len(values):
                ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post",
                        color=color, label=label)
            else:
                ax.plot([], [], color=color, label=label)
        state = BASELINE_LABELS[baseline["state"]]
        ax.set(title=f"g = {g:g}，无噪声时{state}", xlabel="单次主导时长（秒）", ylim=(0, 1.03))
        ax.grid(alpha=.18)
        ax.legend(loc="lower right", frameon=False, fontsize=9)
    axes[0].set_ylabel("时长不超过横轴值的主导段比例")
    fig.savefig(output / "dominance_distributions.png", dpi=170)
    plt.close(fig)
