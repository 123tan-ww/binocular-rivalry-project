"""Plot the withdrawal readout comparison from the experiment's result rows."""

from pathlib import Path

import matplotlib.pyplot as plt


def plot_readout(rows, output):
    """Write the two-model comparison at period 300 to the output directory."""
    models = [("Adaptation-LC", "神经适应模型"), ("Depression-LC", "突触抑郁模型")]
    series = [
        ("crossing_normalized", "按活动交叉计时", "#7792ae"),
        ("endpoint_only_normalized", "只改独占结束时刻", "#378779"),
        ("exclusive_normalized", "全程按独占计时", "#be6531"),
        ("human_counterphase", "人（反相闪烁）", "#303943"),
    ]
    fonts = ["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei", "DejaVu Sans"]
    with plt.rc_context({"font.sans-serif": fonts, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.unicode_minus": False}):
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), sharey=True, layout="constrained")
        for axis, (model, title) in zip(axes, models):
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
        fig.savefig(Path(output) / "readout_comparison.png", dpi=175)
        plt.close(fig)
