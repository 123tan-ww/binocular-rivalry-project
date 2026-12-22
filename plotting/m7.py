"""M7 图表仅使用保存的校准、验证、等时对照数据。"""
import matplotlib.pyplot as plt
import numpy as np

from rivalry.io import read_csv
from .style import MODEL_NAMES, BLUE, ORANGE, DARK

GREY = "#647483"
GREEN = "#127360"
MODELS = tuple(MODEL_NAMES)


def finish(fig, out, name, legend=True):
    if legend:
        fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="outside lower center",
                   ncol=3, frameon=False)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def values(rows, key):
    return np.array([float(r[key]) for r in rows])


def panels(title):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.65), layout="constrained")
    fig.suptitle(title, color=DARK, fontsize=14)
    for ax in axes:
        ax.grid(axis="y", alpha=.13)
    return fig, axes


def calibration(rows, out):
    fig, axes = panels("只用无撤去试次选噪声强度    |    每个候选值 320 条轨迹")
    for ax, model, color in zip(axes, MODELS, (BLUE, ORANGE)):
        data = [r for r in rows if r["model"] == model and r["protocol"] == "main"]
        best = next(r for r in data if int(r["selected"]))
        x, y = float(best["sigma"]), float(best["cv"])
        ax.axhline(.5, ls="--", color=GREY, lw=1.3, label="目标 CV ≈ 0.5")
        ax.plot(values(data, "sigma"), values(data, "cv"), "o-", color=color, ms=4, lw=1.8)
        ax.scatter(x, y, s=110, color=GREEN, zorder=4, edgecolors="white", label="选定值")
        ax.annotate(f"σ = {x:g}\nCV = {y:.3f}", (x, y), xytext=(0, 21),
                    ha="center", textcoords="offset points", color=GREEN, weight="bold")
        ax.set(title=MODEL_NAMES[model], xlabel="OU 噪声标准差 σ", ylabel="基线变异系数 CV",
               ylim=(0, 1.08), xlim=(-.006, .13))
    finish(fig, out, "calibration.png")


def withdrawal(rows, out):
    fig, axes = panels("撤去 B 再恢复，A 还能主导多久？    |    每档 500 次，阴影为模拟均值的 95% 区间")
    for ax, model in zip(axes, MODELS):
        data = [r for r in rows if r["model"] == model and r["protocol"] == "main"]
        x = values(data, "fraction")*100
        pred = values(data, "normalized")*100
        ax.fill_between(x, values(data, "lo")*100, values(data, "hi")*100, alpha=.14, color=BLUE)
        ax.plot(x, values(data, "deterministic")*100, "s--", color=GREY, label="无噪声模型")
        ax.plot(x, values(data, "human")*100, "D-", color=ORANGE, label="人体图 3C 估读均值")
        ax.plot(x, pred, "o-", color=BLUE, label="含噪声模型", lw=2)
        for i in [1, 2, 3]:
            ax.annotate(f"{pred[i]:.1f}%", (x[i], pred[i]), textcoords="offset points",
                        xytext=(0, 10 if i == 1 else -19), ha="center", color=BLUE, weight="bold")
        ax.set(title=MODEL_NAMES[model]+"    σ = "+data[0]["sigma"], xlabel="撤去时长占各自标定基线的比例",
               ylabel="恢复后剩余时长 / 无撤去均值（%）", ylim=(-4, 107), xlim=(-6, 110))
        ax.set_xticks(x, ["0%", "33%", "66%", "100%"])
    finish(fig, out, "withdrawal.png")


def variability(rows, out):
    fig, axes = panels("剩余主导时间的相对波动    |    人体图 4 仅标注论文正文描述的近似端点")
    for ax, model in zip(axes, MODELS):
        data = [r for r in rows if r["model"] == model and r["protocol"] == "main"]
        x = values(data, "fraction")*100
        ax.fill_between(x, values(data, "cv_lo"), values(data, "cv_hi"), color=BLUE, alpha=.13,
                        label="模拟 CV 的 95% 区间")
        ax.plot(x, values(data, "cv"), "o-", color=BLUE, label="模拟 CV", lw=2)
        ax.scatter([0, 100], [.5, 1.], marker="D", edgecolors=ORANGE, s=90, linewidth=1.8,
                   facecolors="none", zorder=5, label="人体跨刺激条件的近似值")
        for a, b in zip(x, values(data, "cv")):
            ax.annotate(f"{b:.3f}", (a, b), textcoords="offset points",
                        xytext=(0, 17 if b > 1 else -22), ha="center", color=BLUE)
        ax.set(title=MODEL_NAMES[model], xlabel="相对撤去时长", ylabel="CV（标准差 / 均值）",
               xlim=(-9, 109), ylim=(.28, 1.30))
        ax.set_xticks(x, ["0%", "33%", "66%", "100%"])
    finish(fig, out, "variability.png")


def fixed_gaps(rows, out):
    fig, axes = panels("同样撤去 66%，实际经过的秒数会改变结论    |    恢复后剩余时长")
    for ax, model in zip(axes, MODELS):
        data = [r for r in rows if r["model"] == model and float(r["fraction"]) == .66]
        for shift, key, label, color in [(-.17, "silent_s", "无噪声", GREY), (.17, "mean_s", "含噪声", BLUE)]:
            bars = ax.bar(np.arange(2)+shift, values(data, key), .31, color=color, label=label)
            ax.bar_label(bars, fmt="%.3f", padding=4, color=DARK)
        ax.set_xticks([0, 1], [f"{label}\n撤去 {float(r['gap_s']):.3f} 秒"
                               for label, r in zip(("原基线的 66%", "加噪基线的 66%"), data)])
        ax.set(title=MODEL_NAMES[model], ylabel="恢复后剩余时间（秒）")
        ax.set_ylim(0, ax.get_ylim()[1]*1.18)
    finish(fig, out, "fixed_gaps.png")


def redraw_figures(data_dir, figures_dir):
    rows = read_csv(data_dir/"summary.csv")
    calibration(read_csv(data_dir/"calibration.csv"), figures_dir)
    withdrawal(rows, figures_dir)
    variability(rows, figures_dir)
    fixed_gaps(read_csv(data_dir/"duration_control.csv"), figures_dir)
