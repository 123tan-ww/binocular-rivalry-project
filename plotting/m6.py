"""只读 M6 已保存的表格重绘四张图。"""

import matplotlib.pyplot as plt
import numpy as np

from rivalry.io import read_csv
from .style import BLUE, DARK, ORANGE


def finish(fig, output, name):
    fig.savefig(output / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def focus_plots(pairs, summary, output):
    groups = sorted({(float(r["g"]), float(r["sigma"])) for r in pairs})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.1), layout="constrained")
    curve, panels = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, layout="constrained")
    for (g, sigma), ax, panel, color in zip(groups, axes, panels, (BLUE, ORANGE), strict=True):
        def match(r):
            return (float(r["g"]), float(r["sigma"])) == (g, sigma) and r["detector"] == "confirmed"

        points = [r for r in pairs if match(r)]
        rows = [r for r in summary if match(r) and r["mean_r"]]
        x, y = np.array([(float(r["current_s"]), float(r["next_s"])) for r in points]).T
        ax.scatter(x, y, color=color, s=11, alpha=.25, edgecolors="none")
        limit = np.ceil(max(x.max(), y.max()) * 1.04)
        ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="本段时长（秒）", ylabel="下一段时长（秒）")
        ax.set_title(f"g = {g:.2f}    |    {len(x):,} 对相邻主导段", color=color, fontsize=12)
        ax.grid(alpha=.14)
        lag, observed, low, high = [[float(r[key]) for r in rows]
                                    for key in ("lag", "mean_r", "null_low", "null_high")]
        panel.axhline(0, color=DARK, lw=.8)
        panel.fill_between(lag, low, high, color="#dce4eb", label="打乱顺序后的中央 95% 范围")
        panel.plot(lag, observed, "o-", color=color, ms=5, lw=1.7, label="轨迹内相关的均值")
        panel.set(xticks=lag, xlabel="间隔的段数 k", ylabel="平均相关系数")
        panel.set_title(f"g = {g:.2f}", color=color, fontsize=12)
        panel.set_ylim(min(-.16, min(observed + low) - .04), max(.44, max(observed + high) + .08))
        panel.text(1.25, observed[0] + .015, f"{observed[0]:.3f}", color=color, weight="bold")
        panel.legend(frameon=False, fontsize=9, loc="upper right")
        panel.grid(axis="y", alpha=.16)
    fig.suptitle(f"相邻主导段的时长    |    噪声标准差 {sigma:.2f}", color=DARK, fontsize=14)
    curve.suptitle(f"隔几段还能看到相关？    |    噪声标准差 {sigma:.2f}", color=DARK, fontsize=14)
    finish(fig, output, "adjacent_pairs.png")
    finish(curve, output, "lag_profile.png")


def heatmap(summary, output):
    rows = [r for r in summary if r["detector"] == "confirmed" and r["lag"] == "1"]
    gs = sorted({float(r["g"]) for r in rows})
    sigmas = sorted({float(r["sigma"]) for r in rows})
    matrix = np.full((len(sigmas), len(gs)), np.nan)
    for row in rows:
        if row["mean_r"]:
            matrix[sigmas.index(float(row["sigma"])), gs.index(float(row["g"]))] = float(row["mean_r"])
    fig, ax = plt.subplots(figsize=(7.2, 3.3), layout="constrained")
    cmap = plt.get_cmap("RdBu").with_extremes(bad="#eceff1")
    limit = max(.4, np.nanmax(abs(matrix)))
    mesh = ax.imshow(matrix, aspect="auto", vmin=-limit, vmax=limit, cmap=cmap)
    for (i, j), value in np.ndenumerate(matrix):
        label = f"{value:.3f}" if np.isfinite(value) else "样本不足"
        ax.text(j, i, label, ha="center", va="center", fontsize=12,
                color="white" if abs(value) > .57*limit else DARK)
    ax.set_xticks(range(len(gs)), [f"{g:.2f}" for g in gs])
    ax.set_yticks(range(len(sigmas)), [f"{s:.2f}" for s in sigmas])
    ax.set(xlabel="适应强度 g", ylabel="噪声标准差")
    ax.set_title("不同适应强度和噪声水平下的相邻相关", color=DARK, pad=12)
    fig.colorbar(mesh, ax=ax, label="平均相关系数")
    finish(fig, output, "lag1_heatmap.png")


def control_plot(rows, runs, output):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True, layout="constrained")
    for ax, key, held, label, color in zip(axes, ("tau_a", "tau_n"), ("tau_n", "tau_a"),
                                          ("适应时间常数", "噪声相关时间"), (BLUE, ORANGE)):
        def subset(table):
            return sorted((r for r in table if r[held] == rows[0][held]), key=lambda r: float(r[key]))

        selected = subset(rows)
        x = np.arange(len(selected))
        for seed in sorted({r["seed"] for r in runs}):
            points = subset([r for r in runs if r["seed"] == seed])
            ax.plot(x, [float(r["r1"] or "nan") for r in points], "o-", ms=3, lw=1, color="#a5b4bd", alpha=.72)
        means = [float(r["mean_r1"] or "nan") for r in selected]
        ax.plot(x, means, "o-", color=color, lw=2.4)
        for j, y in enumerate(means):
            ax.annotate(f"{y:.3f}", (j, y), xytext=(0, 9), textcoords="offset points",
                        ha="center", color=color, weight="bold", bbox=dict(fc="white", ec="none", alpha=.8, pad=.6))
        ax.set_xticks(x, [f"{float(r[key]):g}" for r in selected])
        ax.set_xlabel(label + "（模型时间单位）")
        ax.margins(x=.15, y=.2)
        ax.grid(axis="y", alpha=.16)
    axes[0].set_ylabel("相邻主导时长的相关系数")
    fig.suptitle("单独改变一个时间常数    |    灰线为各随机种子，彩线为均值", color=DARK, fontsize=13)
    finish(fig, output, "time_scales.png")


def redraw_figures(data_dir, figures_dir):
    summary = read_csv(data_dir / "lag_summary.csv")
    focus_plots(read_csv(data_dir / "adjacent_pairs.csv"), summary, figures_dir)
    heatmap(summary, figures_dir)
    control_plot(read_csv(data_dir / "control_summary.csv"), read_csv(data_dir / "control_seeds.csv"), figures_dir)
