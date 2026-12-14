"""M2 换手前后的神经活动、适应程度以及输入与互抑的状态图。"""

import json

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np

from experiments.common import results_dir
from rivalry.io import read_csv
from .style import BLUE, ORANGE, DARK


def plot_switches(observations, trace, window, figures_dir):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6), sharex=True, sharey=True, layout="constrained")
    relative = np.linspace(-.65, .16, 350)
    for row, (drive, name) in enumerate(((.5, "释放"), (1.5, "逃逸"))):
        source = trace[trace[:, 0] == drive]
        pairs = [obs for obs in observations if float(obs["i"]) == drive]
        # 以换手为零点，按照此前的主导角色对齐两次方向相反的切换。
        for index, event in enumerate(pairs):
            times = float(event["switch_time"]) + relative * float(event["previous_dominance"])
            for role, color in (("former_dominant", BLUE), ("former_suppressed", ORANGE)):
                side = int(event[role]) - 1
                for axis, offset in zip(axes[row], (4, 6)):
                    values = np.interp(times, source[:, 3], source[:, offset + side])
                    axis.plot(relative, values, color=color, alpha=1 if index == 0 else .3)
        for axis in axes[row]:
            axis.axvline(0, color=DARK, ls=":", lw=1)
            axis.axvspan(*window, color="#9eacbc", alpha=.23)
            axis.set_ylim(-.02, 1.02)
            axis.grid(alpha=.16)
        axes[row, 0].set_ylabel(f"{name}（I = {drive:.2f}）")
    axes[0, 0].set_title("群体活动")
    axes[0, 1].set_title("适应程度")
    for axis in axes[-1]:
        axis.set_xlabel("相对换手时刻的时间 / 前一段主导时长")
    fig.legend([Patch(color=BLUE), Patch(color=ORANGE), Patch(color="#9eacbc", alpha=.35)],
               ["原主导方", "原受抑方", "换手前测量区间"],
               loc="outside upper center", ncols=3, frameon=False)
    fig.savefig(figures_dir / "switch_mechanisms.png", dpi=170)
    plt.close(fig)


def plot_map(coarse, refined, figures_dir):
    names = ["SIM_LOW", "OSC", "WTA", "SIM_HIGH", "SIM_MID", "UNRESOLVED", "FAILED"]
    colors = ["#c4dce9", "#378176", "#b95942", "#f3ddb0", "#d5cfe0", "#555d69", "#171717"]
    lookup = {name: i for i, name in enumerate(names)}
    inputs = np.unique([float(r["i1"]) for r in coarse])
    betas = np.unique([float(r["beta"]) for r in coarse])
    grid = np.array([lookup[r["state"]] for r in coarse]).reshape(len(betas), len(inputs))
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-.5, len(names)+.5), cmap.N)
    fig, ax = plt.subplots(figsize=(9.3, 5.4), layout="constrained")
    ax.pcolormesh(inputs, betas, grid, shading="nearest", cmap=cmap, norm=norm)
    ax.scatter([float(r["i1"]) for r in refined], [float(r["beta"]) for r in refined],
               c=[lookup[r["state"]] for r in refined], edgecolors="#333333", linewidths=.35,
               s=10, cmap=cmap, norm=norm)
    examples = ax.scatter([.5, 1.5], [1.1, 1.1], marker="*", s=100, color="white",
                          edgecolors=DARK, label="释放与逃逸示例")
    ax.set(xlabel="共同输入 I", ylabel="互抑强度 β", xlim=(inputs[0], inputs[-1]), ylim=(betas[0], betas[-1]),
           title="神经适应模型的状态分布（两侧等强，无噪声）")
    present = set(grid.ravel()) | {lookup[r["state"]] for r in refined}
    labels = ["低共同活动", "持续交替", "赢家通吃", "高共同活动",
              "中等共同活动", "未确定", "求解失败"]
    legend = [Patch(color=colors[i], label=labels[i]) for i in range(len(names)) if i in present]
    ax.legend(handles=[*legend, examples], loc="upper center", bbox_to_anchor=(.5, -.13),
              ncols=3, frameon=False)
    fig.savefig(figures_dir / "state_map.png", dpi=175)
    plt.close(fig)


def redraw_figures(data_dir, figures_dir):
    source = results_dir("m1") / "data" / "example_trajectories.csv"
    trace = np.loadtxt(source, delimiter=",", skiprows=1)
    settings = json.loads((data_dir.parent / "summary.json").read_text(encoding="utf-8"))
    rows = read_csv(data_dir / "pre_switch_changes.csv")
    plot_switches(rows, trace, settings["measurement_window"], figures_dir)

    grid = read_csv(data_dir / "state_grid.csv")
    coarse = [row for row in grid if row["suite"] == "grid"]
    refined = [row for row in grid if row["suite"] == "boundary"]
    plot_map(coarse, refined, figures_dir)
