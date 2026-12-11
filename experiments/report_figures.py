"""Draw the two Chinese report figures from the saved results."""

from argparse import ArgumentParser
from pathlib import Path

from .common import ROOT, read_csv

import matplotlib.pyplot as plt

BLUE = "#155985"
ORANGE = "#aa4624"
DARK = "#28343c"


def dominance_cycle(output=None):
    directory = ROOT / "results" / "m1"
    rows = [row for row in read_csv(directory / "example_trajectories.csv")
            if float(row["i1"]) == 0.5]
    switches = [row for row in read_csv(directory / "example_switches.csv")
                if float(row["i"]) == 0.5]
    start = next(index for index, row in enumerate(switches) if row["new_side"] == "1")
    times = [float(row["time"]) for row in switches[start:start + 3]]
    middle, end = times[1] - times[0], times[2] - times[0]
    rows = [row for row in rows if times[0] - 35 <= float(row["time"]) <= times[2] + 35]
    time = [float(row["time"]) - times[0] for row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 4.8), sharex=True, layout="constrained")
    for axis, keys, label in zip(axes, [("u1", "u2"), ("a1", "a2")],
                                 ["群体活动", "适应程度"]):
        for key, group, color, style in zip(keys, ["A", "B"], [BLUE, ORANGE], ["-", "--"]):
            axis.plot(time, [float(row[key]) for row in rows], style, c=color,
                      lw=2.4, label=f"群体 {group}")
        for event in (0, middle, end):
            axis.axvline(event, color="#9ca5ab", lw=0.9, zorder=0)
        axis.set(ylabel=label, ylim=(-0.04, 1.04), xlim=(time[0], time[-1]))
    axes[0].set_title("共同输入 0.50 时的一轮交替", loc="left", fontweight="bold")
    axes[0].legend(ncol=2, loc="upper right", bbox_to_anchor=(1, 1.26), frameon=False)
    for position, label in [(middle / 2, "A 主导"), ((end + middle) / 2, "B 主导")]:
        axes[0].text(position, 0.96, label, ha="center", va="top", color=DARK)
    axes[1].set(xticks=[0, middle, end], xticklabels=["0", f"{middle:.1f}", f"{end:.1f}"],
                xlabel="自 A 开始主导起经过的时间（模型单位）")
    destination = directory if output is None else output
    fig.savefig(destination / "主导活动与神经适应.png", dpi=175)
    plt.close(fig)


def stimulus_withdrawal(output=None):
    directory = ROOT / "results" / "psychophysics"
    human = [row for row in read_csv(directory / "human_reference.csv")
             if row["study"] == "Kang2010_3" and row["series"] == "counterphase"]
    model = [row for row in read_csv(directory / "stimulus_withdrawal.csv")
             if float(row["target_period"]) == 300 and float(row["onset_fraction"]) == 0]
    fig, (protocol, result) = plt.subplots(1, 2, figsize=(9.1, 3.65),
                                          layout="constrained")
    protocol.plot([-25, 115], [1, 1], color=BLUE, lw=2.5, label="A 输入")
    protocol.plot([-25, 0, 0, 66, 66, 115], [1, 1, 0, 0, 1, 1], "--",
                  color=ORANGE, lw=2.5, label="B 输入")
    protocol.axvline(66, color="#77818a", lw=0.8, zorder=0)
    protocol.text(33, 0.12, "只撤去 B 输入", ha="center", fontsize=10)
    protocol.annotate("开始测剩余时长", xy=(66, 0.53), xytext=(48, 0.73),
                      ha="center", fontsize=10, arrowprops={"arrowstyle": "->", "color": DARK})
    protocol.set(title="撤去时长为基线的 66%", xlim=(-25, 115), ylim=(-0.12, 1.27),
                 yticks=[0, 1], yticklabels=["零", "原强度"], xticks=[0, 66, 100],
                 xlabel="距 A 开始主导的时间（占基线时长的 %）")
    protocol.legend(ncol=2, loc="upper left", frameon=False)
    curves = [(human, "level", "normalized_duration", "人（反相闪烁条件）", DARK, "o-")]
    for name, label, color, style in [
        ("Adaptation-LC", "神经适应模型", BLUE, "s--"),
        ("Depression-LC", "突触抑郁模型", ORANGE, "^-."),
    ]:
        curves.append(([r for r in model if r["model"] == name], "withdrawal_fraction",
                       "remaining_normalized", label, color, style))
    for rows, x, y, label, color, style in curves:
        rows = sorted(rows, key=lambda row: float(row[x]))
        result.plot([100 * float(r[x]) for r in rows], [100 * float(r[y]) for r in rows],
                    style, color=color, lw=1.9, markersize=5, label=label)
    result.set(title="恢复后 A 还能主导多久", xticks=[0, 33, 66, 100],
               xlabel="撤去时长（占基线时长的 %）", ylabel="剩余主导时长（占基线时长的 %）")
    result.legend(loc="upper right", frameon=False, fontsize=9)
    destination = directory if output is None else output
    fig.savefig(destination / "撤去时长与剩余主导.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write both PNGs to this directory "
                        "(default: their original locations under results/).")
    args = parser.parse_args()
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "sans-serif",
                         "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC",
                                             "Noto Sans SC", "SimHei", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False}):
        dominance_cycle(args.out)
        stimulus_withdrawal(args.out)
