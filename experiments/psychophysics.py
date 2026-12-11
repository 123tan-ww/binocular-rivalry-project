"""Compare the LC models with unilateral contrast and online-adaptation experiments."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from math import log2

from .common import ROOT, options, read_csv, write_csv, write_json
from .m4 import SETUPS, TARGET_PERIOD, TIGHT_SOLVER, simulate_case
from rivalry.metrics import detect_switches

import matplotlib.pyplot as plt


CONTRASTS = (1, .5, .25, .125, .0625)
INPUT_STEPS = (.0025, .005, .01)  # Fraction of reference drive lost per contrast halving.
WITHDRAWAL_FRACTIONS = (0, .33, .66, 1)
COLORS = ("#185c8a", "#b95930")
REFERENCE_COORDINATES = ROOT / "configs/psychophysics_reference.csv"


def human_reference():
    rows = read_csv(REFERENCE_COORDINATES)
    for row in rows:
        row["level"] = float(row["level"])
        zero, top, center = (float(row[key]) for key in ("y_zero", "y_top", "marker_y"))
        row["duration_s"] = (zero - center) / (zero - top) * float(row["top_duration_s"])
    baseline = {(r["study"], r["series"]): r["duration_s"] for r in rows
                if (r["study"], r["level"]) in (("Cao2021_3b", 1), ("Kang2010_3", 0))}
    for row in rows:
        row["normalized_duration"] = row["duration_s"] / baseline[row["study"], row["series"]]
    return rows


def matched_baselines():
    files = ((TARGET_PERIOD, "matched_period_relative_bias.csv"),
             (None, "relative_period_sensitivity.csv"))
    baselines = {}
    for target, filename in files:
        for row in read_csv(ROOT / "results/m4" / filename):
            if float(row["relative_bias"]) == 0:
                key = (int(row.get("target_period", target)), row["model"])
                if row["state"] != "OSC" or abs(float(row["period"]) - key[0]) >= .01 or key in baselines:
                    raise ValueError(f"Invalid matched baseline: {key}")
                baselines[key] = row
    if baselines.keys() != {(period, name) for period in (250, 300, 350) for name in SETUPS}:
        raise ValueError("M4 output must contain both matched models at periods 250, 300, and 350")
    return baselines


def contrast_case(job):
    name, base, step, contrast = job
    fixed = float(base["i"])
    changed = fixed * (1 + step * log2(contrast))
    result = simulate_case(name, (fixed + changed) / 2, (fixed - changed) / 2, tight=True)
    result.update(fixed_contrast=1, varied_contrast=contrast, input_step=step, target_period=TARGET_PERIOD)
    if result["state"] == "OSC":
        result["fixed_normalized"] = result["dominance_1"] / float(base["dominance_1"])
        result["varied_normalized"] = result["dominance_2"] / float(base["dominance_2"])
    return result


def contrast_experiment(baselines, workers):
    jobs = [(name, baselines[TARGET_PERIOD, name], step, contrast)
            for name in SETUPS for step in INPUT_STEPS for contrast in CONTRASTS if contrast != 1]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(contrast_case, jobs))
    for name in SETUPS:
        base = baselines[TARGET_PERIOD, name]
        equal = contrast_case((name, base, INPUT_STEPS[1], 1))
        if equal["state"] != "OSC" or abs(equal["period"] - TARGET_PERIOD) >= .01:
            raise RuntimeError(f"Unilateral contrast experiment did not recover the {name} baseline")
        rows.extend(dict(equal, input_step=step) for step in INPUT_STEPS)
    if any(r["state"] == "FAILED" for r in rows):
        raise RuntimeError("Integration failed in one or more unilateral contrast conditions")
    return sorted(rows, key=lambda r: (r["model"], r["input_step"], -r["varied_contrast"]))


def checked_trajectory(model, params, inputs, initial, duration, solver):
    trace = model.simulate(params, inputs, initial, duration, solver)
    if not trace.success or trace.state.min() < -1e-8 or trace.state.max() > 1 + 1e-8:
        raise RuntimeError(f"Invalid trajectory: {model.__name__}, inputs={inputs}")
    return trace


def remaining_time(model, params, drive, initial, pause, absent, window, solver):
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


def plot_contrast(rows, human, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), sharey=True, layout="constrained")
    for ax, name in zip(axes, SETUPS):
        series = [r for r in rows if r["model"] == name and r["input_step"] == INPUT_STEPS[1]]
        for side, color, label, marker in zip(("fixed", "varied"), COLORS,
                                              ("Fixed at 100%", "Varied contrast"), ("o", "s")):
            ax.plot(range(len(CONTRASTS)), [r.get(f"{side}_normalized", float("nan")) for r in series],
                    marker=marker, color=color, label=f"Model: {label}")
            source = {r["level"]: r["normalized_duration"] for r in human
                      if r["study"] == "Cao2021_3b" and r["series"] == side}
            ax.plot(range(len(CONTRASTS)), [source[c] for c in CONTRASTS], ls="--",
                    marker=marker, markerfacecolor="white", color=color, label=f"Human: {label}")
        for index, row in enumerate(series):
            if row["state"] != "OSC":
                label = "Stable winner" if row["state"] == "ASYM_STEADY" else row["state"]
                ax.annotate(label, (index, .12), xycoords=("data", "axes fraction"),
                            ha="center", rotation=90, color="#4b5563", fontsize=8)
        ax.set_xticks(range(len(CONTRASTS)), [f"{100 * c:g}%" for c in CONTRASTS])
        ax.axhline(1, color="#8c9299", lw=.8, ls=":")
        ax.set(title=name, xlabel="Contrast of the varied stimulus")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Dominance duration / equal-contrast duration")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Human reference: Cao et al. (2021), Fig. 3b",
               loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(output / "unilateral_contrast.png", dpi=170)
    plt.close(fig)


def plot_withdrawal(rows, human, output):
    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    for name, color, marker in zip(SETUPS, COLORS, ("o", "s")):
        series = [r for r in rows if r["model"] == name and r["onset_fraction"] == 0
                  and r["target_period"] == TARGET_PERIOD]
        ax.plot(WITHDRAWAL_FRACTIONS, [r["remaining_normalized"] for r in series],
                label=name, color=color, marker=marker)
    ax.plot(WITHDRAWAL_FRACTIONS, [1 - x for x in WITHDRAWAL_FRACTIONS], label="No withdrawal: time left",
            color="#667085", ls="--")
    source = {r["level"]: r["normalized_duration"] for r in human
              if r["study"] == "Kang2010_3" and r["series"] == "counterphase"}
    ax.plot(WITHDRAWAL_FRACTIONS, [source[x] for x in WITHDRAWAL_FRACTIONS], color="#262a30", ls=":",
            marker="D", markerfacecolor="white", label="Human: Kang & Blake (2010), Fig. 3C")
    ax.set(xticks=WITHDRAWAL_FRACTIONS, xticklabels=[f"{x:.0%}" for x in WITHDRAWAL_FRACTIONS],
           xlabel="Withdrawal duration / baseline dominance duration",
           ylabel="Dominance remaining after return / baseline duration", ylim=(0, None))
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(output / "stimulus_withdrawal.png", dpi=170)
    plt.close(fig)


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


def main():
    args = options("psychophysics", parallel=True)
    baselines = matched_baselines()
    human = human_reference()
    contrast = contrast_experiment(baselines, args.workers)
    withdrawal = withdrawal_experiment(baselines, TIGHT_SOLVER)
    finer_solver = replace(TIGHT_SOLVER, max_step=.5, sample_step=.125)
    change = check_withdrawal(withdrawal, withdrawal_experiment(baselines, finer_solver))
    write_csv(args.out / "unilateral_contrast.csv", contrast)
    write_csv(args.out / "stimulus_withdrawal.csv", withdrawal)
    write_csv(args.out / "human_reference.csv", human)
    plot_contrast(contrast, human, args.out)
    plot_withdrawal(withdrawal, human, args.out)
    write_json(args.out / "settings.json", dict(
        baseline_source="results/m4/matched_period_relative_bias.csv and relative_period_sensitivity.csv",
        contrast_reference="Cao et al. (2021), Fig. 3b left, doi:10.7554/eLife.61581",
        withdrawal_reference="Kang and Blake (2010), Figs. 1, 3A-C, doi:10.3758/APP.72.1.179",
        human_reference_coordinates=str(REFERENCE_COORDINATES.relative_to(ROOT).as_posix()),
        assumed_input_step_per_contrast_halving=INPUT_STEPS,
        contrast_conditions=len(contrast), withdrawal_conditions=len(withdrawal),
        solver=asdict(TIGHT_SOLVER), finer_solver=asdict(finer_solver),
        max_change_in_normalized_withdrawal_latency=change))
    print(f"{len(contrast)} contrast conditions, {len(withdrawal)} withdrawal conditions, "
          f"maximum normalized latency change under refinement {change:.3g}")


if __name__ == "__main__":
    main()
