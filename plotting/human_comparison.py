"""用同一组人体参考值对照两种模型。图上比例均以各自的无扰动时长为分母。"""

import json

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from rivalry.io import read_csv
from .style import BLUE, ORANGE, DARK, MODEL_NAMES


def plot_contrast(rows, human, output, step):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True, layout="constrained")
    for ax, (name, title) in zip(axes, MODEL_NAMES.items()):
        points = [r for r in rows if r["model"] == name and float(r["input_step"]) == step]
        contrasts = [float(r["varied_contrast"]) for r in points]
        for side, color, label, marker in (("fixed", BLUE, "固定侧", "o"), ("varied", ORANGE, "减弱侧", "s")):
            durations = [float(row.get(f"{side}_normalized") or "nan") for row in points]
            ax.plot(range(len(points)), durations, marker=marker, color=color, label=f"模型 · {label}")
            source = {float(r["level"]): float(r["normalized_duration"]) for r in human
                      if r["study"] == "Cao2021_3b" and r["series"] == side}
            ax.plot(range(len(points)), [source[c] for c in contrasts], ls="--", marker=marker,
                    markerfacecolor="white", color=color, label=f"人体 · {label}")
        for index, row in enumerate(points):
            if row["state"] != "OSC":
                label = "单侧持续占优" if row["state"] == "ASYM_STEADY" else row["state"]
                ax.annotate(label, (index, .1), xycoords=("data", "axes fraction"),
                            ha="center", rotation=90, color=DARK, fontsize=8)
        ax.set_xticks(range(len(points)), [f"{100 * c:g}%" for c in contrasts])
        ax.axhline(1, color="#8c9299", lw=.8, ls=":")
        ax.set(title=title, xlabel="减弱侧的光栅对比度")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("单次主导时长（相对于两侧等强时的倍数）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="固定一侧的对比度，逐步降低另一侧的对比度（人体参考为 Cao 等图 3b）",
               loc="outside upper center", ncols=4, frameon=False)
    fig.savefig(output / "unilateral_contrast.png", dpi=170)
    plt.close(fig)


def plot_withdrawal(rows, human, output):
    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    source = {float(r["level"]): float(r["normalized_duration"]) for r in human
              if r["study"] == "Kang2010_3" and r["series"] == "counterphase"}
    levels = sorted(source)
    for (name, title), color, marker in zip(MODEL_NAMES.items(), (BLUE, ORANGE), ("o", "s")):
        model = {float(r["withdrawal_fraction"]): float(r["remaining_normalized"] or "nan") for r in rows
                 if r["model"] == name and float(r["onset_fraction"]) == 0 and int(r["target_period"]) == 300}
        ax.plot(levels, [model[level] for level in levels], label=title, color=color, marker=marker)
    ax.plot(levels, [1 - x for x in levels], label="持续刺激下经过同样的时间（模型）", color="#667085", ls="--")
    ax.plot(levels, [source[x] for x in levels], color=DARK, ls=":", marker="D", markerfacecolor="white",
            label="人体（反相闪烁，图 3C）")
    ax.set(title="恢复 B 后 A 还能主导多久（活动交叉判据）", xticks=levels, ylim=(0, None),
           xlabel="撤去时长占基线单次主导时长的比例", ylabel="剩余主导时长占基线的比例")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(output / "stimulus_withdrawal.png", dpi=170)
    plt.close(fig)


def plot_restoration(rows, human, output):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True, layout="constrained")
    for ax, level in zip(axes, (.33, .66, 1)):
        means = [float(r["normalized_duration"]) for r in human
                 if r["study"] == "Kang2010_3" and float(r["level"]) == level]
        ax.axhspan(min(means), max(means), color="#717680", alpha=.16, label="人体三种条件组均值的范围")
        ax.axhline(0, color="#717680", lw=.8)
        for (name, title), color, marker in zip(MODEL_NAMES.items(), (BLUE, ORANGE), ("o", "s")):
            points = [r for r in rows if r["model"] == name and int(r["target_period"]) == 300
                      and float(r["withdrawal_fraction"]) == level]
            x = [float(r["ramp_fraction"]) for r in points]
            for field, style in (("from_start_normalized", "-"), ("from_full_normalized", "--")):
                values = [float(r[field]) if r[field] not in ("", None) else float("nan") for r in points]
                if style == "-":
                    ax.plot(x, values, color=color, marker=marker, label=title)
                else:
                    ax.plot(x, values, color=color, ls=style)
        ax.set_title(f"撤去时长为基线的 {level:.0%}")
        ax.set_xticks((0, .05, .10, .20))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("恢复后 A 的剩余主导时长占基线的比例")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="outside upper center",
               ncols=3, frameon=False)
    fig.supxlabel("恢复过程耗时占基线单次主导时长的比例\n实线从恢复开始计时，虚线从恢复完成计时")
    fig.savefig(output / "restoration_speed.png", dpi=170)
    plt.close(fig)


def plot_readout(rows, output):
    """主周期为 300，三档撤去时长各比较三种计时方式和人体组均值。"""
    series = [
        ("crossing_normalized", "按活动交叉计时", "#7792ae"),
        ("endpoint_only_normalized", "只改独占结束时刻", "#378779"),
        ("exclusive_normalized", "全程按独占计时", "#4056a1"),
        ("human_counterphase", "人（反相闪烁）", "#303943"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), sharey=True, layout="constrained")
    for axis, (model, title) in zip(axes, MODEL_NAMES.items()):
        selected = sorted((row for row in rows if row["model"] == model
                           and float(row["target_period"]) == 300
                           and float(row["withdrawal_fraction"]) > 0),
                          key=lambda row: float(row["withdrawal_fraction"]))
        if [float(row["withdrawal_fraction"]) for row in selected] != [0.33, 0.66, 1.0]:
            raise ValueError(f"Expected one row per nonzero withdrawal duration for {model}")
        for group, (column, label, color) in enumerate(series):
            positions = [i + (group - 1.5) * 0.215 for i in range(len(selected))]
            values = [100 * float(row[column]) for row in selected]
            bars = axis.bar(positions, values, width=0.195, label=label, color=color)
            axis.bar_label(bars, fmt="%.1f", padding=3, fontsize=8.5, color="#25303a")
        axis.set(title=title, xticks=[0, 1, 2], xticklabels=["33%", "66%", "100%"],
                 xlabel="撤去 B 的时间（占基线时长的比例）")
        axis.set_axisbelow(True)
        axis.yaxis.grid(True, color="#e2e6e8")
        axis.margins(y=0.13)
    axes[0].set_ylabel("恢复后 A 的剩余主导时长（基线的 %）")
    fig.suptitle("按不同规则计时，模型与人的差距怎样变化？", fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(output / "readout_comparison.png", dpi=175)
    plt.close(fig)


def redraw_figures(data_dir, figures_dir):
    human = read_csv(data_dir / "human_reference.csv")
    config = json.loads((data_dir.parent / "contrast_settings.json").read_text(encoding="utf-8"))
    step = config["assumed_input_step_per_contrast_halving"][1]
    plot_contrast(read_csv(data_dir / "unilateral_contrast.csv"), human, figures_dir, step)
    plot_withdrawal(read_csv(data_dir / "stimulus_withdrawal.csv"), human, figures_dir)
    plot_restoration(read_csv(data_dir / "restoration_speed.csv"), human, figures_dir)
    plot_readout(read_csv(data_dir / "readout_comparison.csv"), figures_dir)
