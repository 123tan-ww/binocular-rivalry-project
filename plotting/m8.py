"""只读 M8 结果表，重画四张图。"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from rivalry.io import read_csv
from .style import BLUE, ORANGE, DARK

NAMES = {"inhibition": "纯互抑", "adaptation": "仅适应", "depression": "仅突触抑郁", "mixed": "双反馈"}
COLORS = {"adaptation": BLUE, "depression": ORANGE, "mixed": "#087762"}
MARKERS = {"adaptation": "o", "depression": "s", "mixed": "D"}


def save(fig, out, name):
    fig.savefig(out/(name+".png"), dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def values(rows, name):
    return np.array([float(r[name]) if r[name] else np.nan for r in rows])


def controls(data, out):
    rows = read_csv(data/"traces.csv")
    fig, axs = plt.subplots(2, 2, figsize=(10, 5.4), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("相同输入 0.56 下，只有双反馈组持续交替", color=DARK, fontsize=15)
    for ax, meta in zip(axs.flat, read_csv(data/"controls.csv")):
        name = meta["model"]
        subset = [r for r in rows if r["model"] == name]
        for key, color, label in (("u", BLUE, "群体 A"), ("v", ORANGE, "群体 B")):
            ax.plot(values(subset, "time_s"), values(subset, key), color=color, label=label, lw=2)
        ax.set(title=f'{NAMES[name]}    g = {float(meta["g"]):g}    γ = {float(meta["gamma"]):g}',
               xlim=(0, 12), ylim=(-.02, 1.02))
        ax.grid(alpha=.14)
    for ax in axs[1]:
        ax.set_xlabel("末段时间（秒）")
    fig.supylabel("神经活动", fontsize=10)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    save(fig, out, "controls")


def landscape(data, out):
    rows = read_csv(data/"grid.csv")
    gs, gammas = (np.unique(values(rows, key)) for key in ("g", "gamma"))
    keys = ["unconfirmed", "faster", "slower", "other"]
    colors = ["#e1e7ee", "#147765", "#d6813e", "#8070ac"]
    labels = ["未全部确认交替", "加快", "减慢", "其他"]
    rates = np.full((len(gammas), len(gs)), np.nan)
    trend = np.zeros_like(rates, dtype=int)
    for r in rows:
        if float(r["drive"]) == .56:
            index = np.searchsorted(gammas, float(r["gamma"])), np.searchsorted(gs, float(r["g"]))
            trend[index] = keys.index(r["trend"])
            if r["rate"]:
                rates[index] = float(r["rate"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1), layout="constrained")
    axes[0].set_title("I = 0.56 时的切换率（次/秒）")
    axes[1].set_title("共同输入 0.55 → 0.56 → 0.57")
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(colors[0])
    image = axes[0].imshow(rates, cmap=cmap, origin="lower")
    fig.colorbar(image, ax=axes[0], shrink=.78)
    axes[1].imshow(trend, cmap=ListedColormap(colors), vmin=0, vmax=3, origin="lower")
    for ax in axes:
        ax.set(xticks=np.arange(len(gs))[::2], xticklabels=[f"{g:.2f}" for g in gs[::2]],
               yticks=np.arange(len(gammas))[::2], yticklabels=[f"{y:.1f}" for y in gammas[::2]],
               xlabel="适应强度 g", ylabel="资源消耗 γ")
        ax.scatter(4, 3, marker="*", s=180, facecolor="#ffe393", edgecolor=DARK)
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
               title="星号为双反馈示例，左图灰色为未确认交替，右图颜色表示切换趋势",
               ncol=4, loc="outside lower center", frameon=False)
    save(fig, out, "landscape")


def curves(ax, rows, attr, levels):
    for name, color in COLORS.items():
        part = [r for r in rows if r["model"] == name]
        assert list(values(part, attr)) == levels
        ax.plot(100*values(part, "predicted"), color=color, label=NAMES[name],
                marker=MARKERS[name], lw=2, ms=6)
    ax.plot(100*values(part, "human"), "--^", color=DARK, lw=1.6, label="人体图上估读")
    ax.grid(alpha=.16)


def predictions(data, out):
    rows = read_csv(data/"contrast.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5), layout="constrained")
    for ax, side, label in zip(axes, ("fixed", "varied"), ("A 侧输入固定", "B 侧输入减弱")):
        part = [r for r in rows if r["side"] == side and float(r["step"]) == .005]
        curves(ax, part, "contrast", [1., .5, .25, .125, .0625])
        ax.set(title=label, xticks=range(5), xticklabels=["100", "50", "25", "12.5", "6.25"],
               xlabel="B 侧对比度（%）", ylabel="主导时长占基线比例（%）")
    fig.suptitle("对比度每减半，B 输入减少基线的 0.5%    |    停止交替后不再连线", fontsize=14)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    save(fig, out, "contrast")

    rows = read_csv(data/"withdrawal.csv")
    fig, (ax, err) = plt.subplots(1, 2, figsize=(10.5, 4.8), width_ratios=[1.25, 1], layout="constrained")
    curves(ax, rows, "fraction", [0., .33, .66, 1.])
    ax.set(xticks=range(4), xticklabels=["0","0.495","0.990","1.500"], xlabel="模型撤去时长（秒）",
           ylabel="剩余时长占基线比例（%）", title="各模型的基线均为 1.5 秒")
    for j, (key, color) in enumerate(COLORS.items()):
        part = [r for r in rows if r["model"] == key and float(r["fraction"]) > 0]
        bars = err.bar(np.arange(3)+(j-1)*.25, values(part, "error_pp"), color=color, width=.24)
        err.bar_label(bars, fmt="%.1f", fontsize=9, padding=3)
    err.set(title="各撤去档的绝对误差", ylabel="百分点", xticks=range(3),
            xticklabels=["33%", "66%", "100%"], xlabel="撤去占基线比例", ylim=(0,43))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    save(fig, out, "withdrawal")


def redraw_figures(data, out):
    out.mkdir(parents=True, exist_ok=True)
    controls(data, out)
    landscape(data, out)
    predictions(data, out)
