"""A 开始主导后临时撤去 B 的输入，测从恢复输入到活动交叉的时间。"""

from dataclasses import asdict

from plotting.human_comparison import plot_withdrawal
from rivalry.dominance import detect_switches
from rivalry.io import write_csv, write_json
from .common import ROOT, options
from .m4_model_comparison import SETUPS, TIGHT_SOLVER
from .psychophysics import (
    BASELINE_DIR, FINE_SOLVER, REFERENCE_COORDINATES, WITHDRAWAL_FRACTIONS,
    checked_trajectory, human_reference, matched_baselines,
)


def remaining_time(model, params, drive, initial, pause, absent, window, solver):
    # 撤去只改变 B 的外部输入。恢复时延续两侧的活动和慢变量。
    restored = initial
    if pause > 0:
        gap = checked_trajectory(model, params, (drive, absent), initial, pause, solver)
        events = detect_switches(gap.t, gap.u, gap.dense)
        restored = gap.state[-1]
        if (events.side == 2).any() or restored[0] < restored[1] - 1e-9:
            return "lost_during_withdrawal", None, restored
    trace = checked_trajectory(model, params, (drive, drive), restored, window, solver)
    events = detect_switches(trace.t, trace.u, trace.dense)
    losses = events.t[events.side == 2]
    if not len(losses):
        return "no_switch_in_window", None, restored
    return "switch_observed", float(losses[0]), restored


def withdrawal_experiment(baselines, solver):
    rows = []
    for (target, name), base in sorted(baselines.items()):
        model, params, initial, slow_name = SETUPS[name]
        drive = float(base["i"])
        trajectory = checked_trajectory(model, params, (drive, drive), initial,
                                        50 * getattr(params, slow_name), solver)
        events = detect_switches(trajectory.t, trajectory.u, trajectory.dense)
        starts = events.t[events.side == 1]
        last_start = starts[-2]
        ends = events.t[(events.t > last_start) & (events.side == 2)]
        baseline = float(ends[0] - last_start)
        if abs(starts[-1] - last_start - target) >= .01 or abs(baseline - target / 2) >= .01:
            raise RuntimeError(f"Withdrawal baseline does not match for {name} at {target}")

        # 主分析在 A 刚占优时撤去 B，另用延后 10% 的起点作对照。
        for phase in (0, .1):
            state = trajectory.dense(last_start + phase * baseline)
            for fraction in WITHDRAWAL_FRACTIONS:
                pause = fraction * baseline
                status, latency, at_restore = remaining_time(
                    model, params, drive, state, pause, 0, 5 * target, solver)
                rows.append(dict(model=name, target_period=target, i=drive, absent_input=0,
                                 onset_fraction=phase, withdrawal_fraction=fraction, withdrawal_time=pause,
                                 baseline_dominance=baseline, status=status, remaining=latency,
                                 remaining_normalized=None if latency is None else latency / baseline,
                                 continuous_control=max(0, baseline - phase * baseline - pause),
                                 activity_a_at_restore=at_restore[0], activity_b_at_restore=at_restore[1],
                                 slow_a_at_start=state[2], slow_b_at_start=state[3],
                                 slow_a_at_restore=at_restore[2], slow_b_at_restore=at_restore[3]))
    return rows


def check_withdrawal(rows, finer):
    max_change = 0
    for row, other in zip(rows, finer, strict=True):
        if row["status"] != other["status"]:
            raise RuntimeError("Withdrawal event status changed in the finer solver check")
        if row["remaining"] is not None:
            max_change = max(max_change, abs(row["remaining_normalized"] - other["remaining_normalized"]))
        if row["withdrawal_fraction"] == 0 and abs(row["remaining"] - row["continuous_control"]) >= .01:
            raise RuntimeError("Zero-withdrawal result does not match the unperturbed orbit")
    if max_change >= .001:
        raise RuntimeError("Withdrawal latency did not converge under solver refinement")
    return max_change


def run_withdrawal(output, baselines, human):
    rows = withdrawal_experiment(baselines, TIGHT_SOLVER)
    change = check_withdrawal(rows, withdrawal_experiment(baselines, FINE_SOLVER))
    write_csv(output / "data" / "stimulus_withdrawal.csv", rows)
    plot_withdrawal(rows, human, output / "figures")
    write_json(output / "withdrawal_settings.json", dict(
        baseline_source=BASELINE_DIR.relative_to(ROOT).as_posix(),
        withdrawal_reference="Kang and Blake (2010), Figs. 1, 3A-C, doi:10.3758/APP.72.1.179",
        human_reference_coordinates=REFERENCE_COORDINATES.relative_to(ROOT).as_posix(),
        withdrawal_conditions=len(rows), solver=asdict(TIGHT_SOLVER), finer_solver=asdict(FINE_SOLVER),
        max_change_in_normalized_withdrawal_latency=change))
    print(f"{len(rows)} withdrawal conditions, maximum normalized latency change {change:.3g}")


def main():
    args = options("psychophysics")
    human = human_reference()
    write_csv(args.out / "data" / "human_reference.csv", human)
    run_withdrawal(args.out, matched_baselines(), human)


if __name__ == "__main__":
    main()
