"""M6.4～M6.6：连续反馈、分窗及标定敏感性。"""
import matplotlib.pyplot as plt
import numpy as np

from rivalry.io import read_csv
from .style import BLUE, ORANGE, DARK

GREEN = "#217c6e"
GREY = "#657884"
STYLES = [(-1., "反转", ORANGE), (0., "固定", GREY), (1., "原样", BLUE), (1.5, "放大", GREEN)]


def panels(title, share=True):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7), layout="constrained", sharey=share)
    fig.suptitle(title, color=DARK, fontsize=14)
    for ax, g in zip(axes, (.30, .50)):
        ax.set_title(f"适应强度 g = {g:.2f}", color=DARK)
        ax.grid(axis="y", alpha=.15)
    return fig, axes


def save(fig, out, filename, legend=True):
    if legend:
        fig.legend(*fig.axes[0].get_legend_handles_labels(), ncol=4, loc="outside lower center", frameon=False)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/filename, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def redraw_closed(data, out):
    runs = read_csv(data/"by_seed.csv")
    rows = read_csv(data/"summary.csv")
    fig, axes = panels("持续干预下的相邻时长相关    |    细线为各条轨迹，粗线为 24 个种子的均值")
    for g, ax in zip((.3, .5), axes):
        stats = [r for r in rows if float(r["g"]) == g]
        x = [float(r["scale"]) for r in stats]
        y = [float(r["r1"]) for r in stats]
        selected = [r for r in runs if float(r["g"]) == g]
        for seed in sorted({r["seed"] for r in selected}):
            series = {float(r["scale"]): float(r["r1"]) for r in selected if r["seed"] == seed}
            ax.plot(x, [series[k] for k in x], color=BLUE, alpha=.13, lw=1)
        ax.axhline(0, ls="--", color=GREY, lw=1)
        ax.plot(x, y, "o-", color=BLUE, lw=2.6)
        for a, b in zip(x, y):
            ax.annotate(f"{b:.3f}", (a, b), xytext=(0, 12), textcoords="offset points",
                        ha="center", color=DARK, weight="bold", bbox=dict(fc="white", ec="none", alpha=.85, pad=1))
        ax.set_xticks(x, ["−1\n反转", "0\n固定", "0.5\n减半", "1\n原样", "1.5\n放大"])
        ax.set(xlim=(-1.23, 1.74), ylim=(-.58, .61), xlabel="每次交接的缩放系数 λ")
    axes[0].set_ylabel("连续序列的滞后 1 段相关")
    save(fig, out, "closed_loop.png", False)

    fig, axes = panels("同一噪声路径下的真实序列    |    g = 0.50，种子 9101，前 30 个完整段")
    events = [r for r in read_csv(data/"episodes.csv") if r["seed"] == "9101" and float(r["g"]) == .5]
    top = max(float(r["duration_s"]) for r in events
              if int(r["episode"]) <= 30 and float(r["scale"]) in (-1, 1))
    for ax, (scale, title, color) in zip(axes, (STYLES[2], STYLES[0])):
        values = [float(r["duration_s"]) for r in events if float(r["scale"]) == scale]
        ax.plot(np.arange(1, 31), values[:30], "o-", ms=4, color=color)
        ax.set(title=f"{title}    全程相邻相关 {np.corrcoef(values[1:], values[:-1])[0, 1]:.3f}",
               xlabel="各自的主导段序号", ylim=(0, 1.08*top))
    axes[0].set_ylabel("主导时长（秒）")
    save(fig, out, "sequences.png", False)


def redraw_persistence(data, out):
    rows = read_csv(data/"summary.csv")
    for windows in (True, False):
        fig, axes = panels("连续运行 20 分钟，反转效果能维持吗？    |    12 个新种子" if windows else
                           "隔几段还能看到关联？    |    20 分钟整段序列，12 个新种子")
        for ax, g in zip(axes, (.3, .5)):
            ax.axhline(0, ls="--", color=GREY, lw=.9)
            for k, label, color in STYLES:
                stats = {int(r["block"]): r for r in rows if float(r["g"]) == g and float(r["scale"]) == k}
                if windows:
                    x = np.arange(1, 5)
                    y, lo, hi = np.array([[float(stats[i][v]) for v in ("r1", "lo", "hi")] for i in x]).T
                    ax.fill_between(x, lo, hi, color=color, alpha=.09)
                    ax.set_xticks(x, ["0–5", "5–10", "10–15", "15–20"])
                    ax.set_xlabel("连续观察窗（分钟），阴影为逐窗 95% 区间")
                else:
                    x = np.arange(1, 6)
                    y = [float(stats[0][f"r{i}"]) for i in x]
                    ax.set_xticks(x)
                    ax.set_xlabel("滞后段数")
                ax.plot(x, y, "o-", label=label, color=color, lw=2, ms=5)
            ax.set_ylim(-.51, .49)
        axes[0].set_ylabel("平均相关系数")
        save(fig, out, "windows.png" if windows else "lags.png")


def redraw_centers(data, out):
    rows = read_csv(data/"summary.csv")
    fig, axes = panels("改变参考差值对连续反转的影响    |    12 个新种子", False)
    for ax, metric, heading in zip(axes, ("r1", "mean_s"), ("相邻时长相关", "平均主导时长（秒）")):
        ax.set_title(heading)
        for g, color in ((.30, BLUE), (.50, ORANGE)):
            pts = [r for r in rows if float(r["g"]) == g and float(r["scale"]) == -1]
            x = [float(r["factor"]) for r in pts]
            y = [float(r[metric]) for r in pts]
            ax.plot(x, y, "o-", label=f"反转，g = {g:.2f}", color=color, lw=2)
            for i, j in zip(x, y):
                ax.annotate(f"{j:.3f}", (i, j), xytext=(0, 9), textcoords="offset points", ha="center",
                            color=color, weight="bold")
        ax.set_xticks([.8, 1, 1.2], ["80%", "100%", "120%"])
        ax.set_xlabel("实际采用的中心占原标定值的比例")
        ax.margins(x=.12, y=.23)
    save(fig, out, "center_shift.png")
