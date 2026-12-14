"""M2 对齐换手时刻，逐项关闭机制，绘制不同输入与互抑强度下的状态图。"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import groupby

import numpy as np

from rivalry.io import read_csv, write_csv, write_json
from .common import options, results_dir, settings, state_counts
from .simulation import evaluate, make_job, run_point


MEASUREMENT_WINDOW = (-.25, -.05)


def mechanism(data_dir):
    """对比换手前主导方的活动降幅和受抑方的回升量。"""
    source = results_dir("m1") / "data"
    data = np.loadtxt(source / "example_trajectories.csv", delimiter=",", skiprows=1)
    events = read_csv(source / "example_switches.csv")
    rows = []
    for drive, mechanism_name in ((0.5, "Release"), (1.5, "Escape")):
        trace = data[data[:, 0] == drive]
        switches = [row for row in events if float(row["i"]) == drive]
        # 取相邻两次换手，按各自前一段主导时长定位测量窗，避开最后的快速跳变。
        for previous, event in zip(switches[-4:-2], switches[-3:-1]):
            crossing = float(event["time"])
            duration = crossing - float(previous["time"])
            rising = int(event["new_side"]) - 1
            falling = 1 - rising
            left, right = crossing + np.array(MEASUREMENT_WINDOW) * duration
            before = [np.interp([left, right], trace[:, 3], trace[:, 4 + side]) for side in (falling, rising)]
            decline = float(before[0][0] - before[0][1])
            rise = float(before[1][1] - before[1][0])
            rows.append(dict(i=drive, example=mechanism_name, switch_time=crossing,
                             former_dominant=falling + 1, former_suppressed=rising + 1,
                             previous_dominance=duration, activity_drop=decline, activity_rise=rise,
                             earlier_change="dominant_drop" if decline > rise else "suppressed_rise"))
    write_csv(data_dir / "pre_switch_changes.csv", rows)
    return rows


def ablations(config, data_dir):
    results = []
    for drive in (.5, 1.5):
        job = make_job(config, "baseline", 1.1, drive)
        for label, changed in (("baseline", {}), ("no_adaptation", {"g": 0}),
                               ("no_inhibition", {"beta": 0})):
            results.append(run_point(replace(job, suite=label, params=replace(job.params, **changed))))
    write_csv(data_dir / "ablations.csv", results)
    if [r["state"] for r in results if r["suite"] == "baseline"] != ["OSC", "OSC"]:
        raise RuntimeError("The two M1 reference cases must reproduce periodic alternation.")
    return results


def boundary_intervals(rows):
    intervals = []
    for beta, group in groupby(rows, key=lambda row: row["beta"]):
        points = list(group)
        for left, right in zip(points[:-1], points[1:]):
            if left["state"] != right["state"]:
                intervals.append(dict(beta=beta, i_left=left["i1"], i_right=right["i1"],
                                      state_left=left["state"], state_right=right["state"]))
    return intervals


def refine_jobs(config, rows):
    # 只加密相邻标签不同的区间，保留一端未定的边界。
    targets = []
    for interval in boundary_intervals(rows):
        drive = round((interval["i_left"] + interval["i_right"]) / 2, 5)
        targets.append(make_job(config, "boundary", interval["beta"], drive))
    return targets


def check_m1(coarse):
    old = {(float(r["beta"]), float(r["i1"])): r["state"]
           for r in read_csv(results_dir("m1") / "data" / "sweep.csv")}
    checks = []
    # 粗网格与 M1 的重合点位于 β = 0.9 和 1.1 两条切片上。
    for row in coarse:
        key = (row["beta"], row["i1"])
        if key in old:
            checks.append(dict(beta=key[0], i=key[1], m1_state=old[key], m2_state=row["state"]))
    return checks


def main():
    args = options("m2", parallel=True)
    config = settings()
    data_dir = args.out / "data"
    observations = mechanism(data_dir)
    comparisons = ablations(config, data_dir)
    jobs = [make_job(config, "grid", beta / 1000, drive / 1000)
            for beta in range(350, 1201, 25) for drive in range(0, 2001, 50)]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        coarse = evaluate(executor, jobs, "M2 coarse map")
        write_csv(data_dir / "coarse_grid.csv", coarse)
        refined = evaluate(executor, refine_jobs(config, coarse), "M2 boundary midpoints")
    full = sorted(coarse + refined, key=lambda row: (row["beta"], row["i1"]))
    write_csv(data_dir / "state_grid.csv", full)
    write_csv(data_dir / "boundary_intervals.csv", boundary_intervals(full))
    checks = check_m1(coarse)
    write_csv(data_dir / "m1_slice_check.csv", checks)
    result = dict(coarse_points=len(coarse), midpoint_points=len(refined), states=state_counts(full),
                  matching_m1_points=sum(r["m1_state"] == r["m2_state"] for r in checks),
                  m1_points=len(checks), ablation_states=[r["state"] for r in comparisons],
                  pre_switch_patterns=[r["earlier_change"] for r in observations],
                  measurement_window=MEASUREMENT_WINDOW, m1_config=config["model"])
    write_json(args.out / "summary.json", result)
    from plotting.m2 import redraw_figures
    redraw_figures(data_dir, args.out / "figures")
    print(result, flush=True)


if __name__ == "__main__":
    main()
