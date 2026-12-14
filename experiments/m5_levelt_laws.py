"""M5：同时增强两侧刺激，比较连续交替区间内的切换率趋势与 Levelt 第四命题。"""

from itertools import groupby

from rivalry.io import read_csv, write_csv, write_json
from .common import ROOT, options, results_dir
from plotting.m5 import plot_rates


BETAS = (.9, 1.1)
TREND_TOLERANCE = 5e-5


def direction(left, right):
    change = (right["switches_per_unit"] - left["switches_per_unit"]) / left["switches_per_unit"]
    if abs(change) <= TREND_TOLERANCE:
        return "near_flat"
    return "faster" if change > 0 else "slower"


def switch_rates(source):
    table = []
    for row in source:
        beta, drive = float(row["beta"]), float(row["i1"])
        if beta not in BETAS:
            continue
        # 完整周期内 A、B 各接替一次。未确认稳定交替时，周期和切换率都留空。
        period = float(row["period"]) if row["period"] and row["state"] == "OSC" else None
        table.append(dict(beta=beta, i=drive, state=row["state"], period=period,
                          switches_per_unit=2 / period if period is not None else None))
    return table


def trend_intervals(table):
    """按输入从低到高合并同方向的相邻变化，遇到非交替状态就断开。"""
    intervals = []
    for (beta, state), points in groupby(table, key=lambda row: (row["beta"], row["state"])):
        if state != "OSC":
            continue
        run = list(points)
        pairs = zip(run, run[1:])
        for trend, group in groupby(pairs, key=lambda pair: direction(*pair)):
            sequence = list(group)
            first, last = sequence[0][0], sequence[-1][1]
            intervals.append(dict(beta=beta, i_start=first["i"], i_end=last["i"], trend=trend,
                                  rate_start=first["switches_per_unit"], rate_end=last["switches_per_unit"],
                                  adjacent_steps=len(sequence)))
    return intervals


def redraw_figures(data_dir, figures_dir):
    plot_rates(read_csv(data_dir / "switch_rates.csv"), read_csv(data_dir / "trend_intervals.csv"),
               figures_dir)


def main():
    args = options("m5")
    source = results_dir("m1") / "data" / "sweep.csv"
    data_dir = args.out / "data"
    table = switch_rates(read_csv(source))
    intervals = trend_intervals(table)
    write_csv(data_dir / "switch_rates.csv", table)
    write_csv(data_dir / "trend_intervals.csv", intervals)
    write_json(args.out / "settings.json", dict(source=source.relative_to(ROOT).as_posix(), betas=BETAS,
               rate="2 / full period", near_flat_relative_step=TREND_TOLERANCE,
               reference="Brascamp & Klink 2015, §§4.5–4.7; Platonov & Goossens 2013"))
    redraw_figures(data_dir, args.out / "figures")
    for value in intervals:
        print(value)


if __name__ == "__main__":
    main()
