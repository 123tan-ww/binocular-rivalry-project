"""M4：复现突触抑郁模型，再匹配两模型的自然周期，检验输入失衡的效应。"""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import groupby

from scipy.optimize import brentq

from rivalry.io import read_csv, write_csv, write_json
from .common import BOOTSTRAP, options, results_dir, state_counts
from plotting.m4 import bias_plot, comparison_plot, plot_relative_states
from rivalry.models import adaptation, depression
from rivalry.integration import SolverOptions
from rivalry.dynamics import classify_dynamics
from rivalry.dominance import detect_switches


SETUPS = {
    "Adaptation-LC": (adaptation, adaptation.Parameters(beta=1.1), BOOTSTRAP, "tau_a"),
    "Depression-LC": (depression, depression.Parameters(), (.6, .4, 1, 1), "tau_d"),
}
BASE_SOLVER = SolverOptions()
TIGHT_SOLVER = SolverOptions(rtol=1e-10, atol=1e-12, max_step=1, sample_step=.25)
TARGET_PERIOD = 300
BIASES = (0, .001, -.001, .002, -.002, .005, -.005, .0075, -.0075, .01, -.01, .02, -.02)
RELATIVE_BIASES = (0, .0025, .005, .0066, .01, .0125, .015, .02, .025)


def simulate_case(name, drive, bias=0, *, tight=False, initial=None):
    model, params, default, slow_name = SETUPS[name]
    solver = TIGHT_SOLVER if tight else BASE_SOLVER
    # 一侧加、另一侧减，保持两侧输入的平均值为 drive。
    inputs = (drive + bias, drive - bias)
    initial = default if initial is None else initial
    slow = getattr(params, slow_name)
    for multiples in (50, 100, 200):
        duration = multiples * slow
        trajectory = model.simulate(params, inputs, initial, duration, solver)
        row = classify_dynamics(trajectory, params, inputs, .4 * duration, model=model)
        if row["state"] != "UNRESOLVED":
            break
    return dict(model=name, i=drive, bias=bias, i1=inputs[0], i2=inputs[1], initial=list(initial),
                **asdict(params), **asdict(solver), duration=duration, **row)


def depression_point(drive):
    return simulate_case("Depression-LC", drive)


def osc_groups(rows):
    return [list(group) for label, group in groupby(rows, key=lambda row: row["state"])
            if label == "OSC"]


def confirm_figure4a(executor, output):
    # Shpiro 等（2007）作者稿第 22 页图 4A。图 4B 给出共用横轴，裁剪和刻度见 summary.json。
    pixels = [(308.5, 279), (316, 251), (322.5, 212.5), (562, 260.5), (578, 294.5),
              (594, 321), (610, 343)]
    points = [((x-207.5)*.6/(670-207.5), (429.5-y)*600/(429.5-177.5)) for x, y in pixels]
    checks = []
    for (x, y), (drive, figure), model in zip(pixels, points, executor.map(
            depression_point, (item[0] for item in points))):
        value = model.get("period")
        checks.append(dict(x=x, y=y, i=drive, figure_period=figure, state=model["state"], period=value,
                           relative_difference=abs(value-figure)/figure if value is not None else None))
    write_csv(output / "figure4a_comparison.csv", checks)
    return checks


def match_period(name, sweep, target=TARGET_PERIOD):
    """只在高输入交替区找目标周期，避免选到另一个周期相同的输入。"""
    upper = osc_groups(sweep)[-1]
    for left, right in zip(upper[:-1], upper[1:]):
        if left["period"] >= target >= right["period"]:
            break
    else:
        raise RuntimeError(f"Cannot bracket T={target} on the high-input branch of {name}")

    def discrepancy(drive):
        result = simulate_case(name, drive, tight=True)
        if result["state"] != "OSC":
            raise RuntimeError(f"Period matching left the stable oscillatory branch: {name}, I={drive}")
        return result["period"] - target

    return brentq(discrepancy, left["i"], right["i"], xtol=2e-8)


def biased_case(name, drive, bias):
    default = SETUPS[name][2]
    # 反向偏置时也交换两侧的初态，用来检验两套结果是否互为镜像。
    initial = tuple(default[i] for i in (1, 0, 3, 2)) if bias < 0 else default
    row = simulate_case(name, drive, bias, initial=initial, tight=True)
    row["relative_bias"] = bias / drive
    if row["state"] == "OSC":
        row["dominance_contrast"] = ((row["dominance_1"]-row["dominance_2"])
                                     /(row["dominance_1"]+row["dominance_2"]))
    return row


def bias_response(matched, output, *, relative=False):
    shifts = BIASES
    if relative:
        shifts = tuple(sorted(set(RELATIVE_BIASES) | {-value for value in RELATIVE_BIASES}))
    rows = []
    for name, drive in matched.items():
        for shift in shifts:
            # 两模型匹配周期所需的输入不同。等比例对照以各自的基线为分母。
            bias = shift * drive if relative else shift
            row = biased_case(name, drive, bias)
            if relative:
                row["relative_bias"] = shift
            rows.append(row)
    filename = "matched_period_relative_bias.csv" if relative else "matched_period_bias.csv"
    write_csv(output / filename, rows)
    return rows


def check_bias_symmetry(rows, *, relative=False, target=TARGET_PERIOD):
    key = "relative_bias" if relative else "bias"
    for _, group in groupby(rows, key=lambda r: r["model"]):
        pairs = {r[key]: r for r in group}
        assert abs(pairs[0]["period"] - target) < .01
        for shift in (value for value in pairs if value > 0):
            positive, negative = pairs[shift], pairs[-shift]
            assert positive["state"] == negative["state"]
            if positive["state"] == "OSC":
                assert abs(positive["dominance_contrast"] + negative["dominance_contrast"]) < 1e-6
            if positive["state"] == "ASYM_STEADY":
                assert positive["winner"] + negative["winner"] == 3


def phase_probes(matched, output):
    """分别从一个稳定周期的 1/4 和 3/4 处施加同样的输入偏置。"""
    rows = []
    for name, drive in matched.items():
        model, params, initial, slow_name = SETUPS[name]
        duration = 50 * getattr(params, slow_name)
        baseline = model.simulate(params, (drive, drive), initial, duration, TIGHT_SOLVER)
        events = detect_switches(baseline.t, baseline.u, baseline.dense)
        rising = events.t[events.side == 1]
        for phase in (.25, .75):
            state = tuple(baseline.dense(rising[-2] + phase * (rising[-1] - rising[-2])))
            row = simulate_case(name, drive, .01, initial=state, tight=True)
            rows.append(dict(phase=phase, **row))
    write_csv(output / "bias_from_orbit.csv", rows)
    return rows


def target_sensitivity(curves, output):
    """把基线完整周期改成 250 和 350，再检查对绝对偏置的响应。"""
    rows = []
    for target in (250, 350):
        for name, sweep in curves:
            drive = match_period(name, sweep, target)
            for bias in (0, .005, .01):
                rows.append(dict(target_period=target, **simulate_case(name, drive, bias, tight=True)))
    write_csv(output / "period_target_sensitivity.csv", rows)
    return rows


def relative_target_case(job):
    target, name, drive, relative = job
    return dict(biased_case(name, drive, drive * relative), target_period=target, relative_bias=relative)


def relative_period_sensitivity(absolute_rows, output, workers):
    """沿用上一步匹配出的输入，对两个周期各施加同一组百分比偏置。"""
    baselines = [r for r in absolute_rows if float(r["bias"]) == 0]
    shifts = (*(-r for r in reversed(RELATIVE_BIASES[1:])), *RELATIVE_BIASES)
    jobs = [(int(r["target_period"]), r["model"], float(r["i"]), shift)
            for r in baselines for shift in shifts]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(relative_target_case, jobs))
    for target, group in groupby(rows, key=lambda r: r["target_period"]):
        check_bias_symmetry(list(group), relative=True, target=target)
    write_csv(output / "relative_period_sensitivity.csv", rows)


def adaptation_curve():
    return [dict(i=float(row["i1"]), state=row["state"],
                 period=float(row["period"]) if row["period"] else None)
            for row in read_csv(results_dir("m1") / "data" / "sweep.csv") if float(row["beta"]) == 1.1]


def redraw_figures(data_dir, figures_dir):
    # 重画时使用这批数据实际匹配的周期，并用两份偏置表的零偏置行核对。
    summary = json.loads((data_dir.parent / "summary.json").read_text(encoding="utf-8"))
    target = summary["target_period"]
    absolute = read_csv(data_dir / "matched_period_bias.csv")
    relative = read_csv(data_dir / "matched_period_relative_bias.csv")
    for rows in (absolute, relative):
        baseline = [r for r in rows if float(r["bias"]) == 0]
        if len(baseline) != 2 or not all(r["state"] == "OSC" and abs(float(r["period"]) - target) < .01
                                         for r in baseline):
            raise ValueError("零偏置下的两个模型周期与 summary.json 不符，请核对是否为同一批结果。")

    depression_curve = read_csv(data_dir / "depression_sweep.csv")
    markers = read_csv(data_dir / "figure4a_comparison.csv")
    comparison_plot(adaptation_curve(), depression_curve, markers, figures_dir)
    bias_plot(absolute, figures_dir, target, relative=False)
    bias_plot(relative, figures_dir, target, relative=True)
    extra_periods = read_csv(data_dir / "relative_period_sensitivity.csv")
    reference = [dict(row, target_period=target) for row in relative]
    plot_relative_states(extra_periods + reference, figures_dir)


def main():
    args = options("m4", parallel=True)
    data_dir = args.out / "data"
    adapt = adaptation_curve()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        depress = list(executor.map(depression_point, (i/1000 for i in range(0, 651, 5))))
        write_csv(data_dir / "depression_sweep.csv", depress)
        checks = confirm_figure4a(executor, data_dir)

    stable = [s for s, _ in groupby(r["state"] for r in depress if r["state"] != "UNRESOLVED")]
    if stable != ["SIM_LOW", "OSC", "WTA", "OSC", "SIM_HIGH"]:
        raise RuntimeError(f"Unexpected Depression-LC state sequence: {stable}")
    print("M4 Figure 4A state sequence confirmed", flush=True)
    mid = simulate_case("Depression-LC", .30, initial=(.4, .6, 1, 1), tight=True)
    regular = simulate_case("Depression-LC", .30, tight=True)
    write_csv(data_dir / "wta_initial_conditions.csv", [regular, mid])
    assert regular["state"] == mid["state"] == "WTA" and regular["winner"] != mid["winner"]

    curves = (("Adaptation-LC", adapt), ("Depression-LC", depress))
    matched = {name: match_period(name, sweep) for name, sweep in curves}
    rows = bias_response(matched, data_dir)
    relative_rows = bias_response(matched, data_dir, relative=True)
    phases = phase_probes(matched, data_dir)
    absolute_sensitivity = target_sensitivity(curves, data_dir)
    relative_period_sensitivity(absolute_sensitivity, data_dir, args.workers)
    check_bias_symmetry(rows)
    check_bias_symmetry(relative_rows, relative=True)
    result = dict(figure4a_states=stable, counts=state_counts(depress), matched_input=matched,
                  target_period=TARGET_PERIOD, biases=list(BIASES), relative_bias_magnitudes=list(RELATIVE_BIASES),
                  wta_winners=[regular["winner"], mid["winner"]],
                  orbit_probe_states=[dict(model=r["model"], phase=r["phase"], state=r["state"]) for r in phases],
                  figure4a_marker_calibration=dict(pdf_page=22, crop=[150,56,285,211], pixels_per_point=6,
                                                   x0=207.5, x06=670, y0=429.5, y600=177.5),
                  digitized_max_relative_difference=max(r["relative_difference"] for r in checks
                                                        if r["relative_difference"] is not None))
    write_json(args.out / "summary.json", result)
    redraw_figures(data_dir, args.out / "figures")
    print(result, flush=True)


if __name__ == "__main__":
    main()
