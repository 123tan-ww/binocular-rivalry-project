"""Change how quickly the effective input returns after stimulus withdrawal."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

from .common import ROOT, options, read_csv, write_csv, write_json
from .m4 import SETUPS, TARGET_PERIOD, TIGHT_SOLVER
from .psychophysics import COLORS, checked_trajectory, human_reference
from rivalry.metrics import detect_switches

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


SOURCE = ROOT / "results/psychophysics/stimulus_withdrawal.csv"
RAMP_FRACTIONS = (0, .01, .03, .05, .10, .20)
WITHDRAWAL_LEVELS = (.33, .66, 1)
RESTORE_STATE_FIELDS = ("activity_a_at_restore", "activity_b_at_restore", "slow_a_at_restore", "slow_b_at_restore")
FINE_SOLVER = replace(TIGHT_SOLVER, max_step=.5, sample_step=.125)


def restoration_case(job):
    row, fraction, solver = job
    name = row["model"]
    model, params, _, _ = SETUPS[name]
    target = int(row["target_period"])
    drive, baseline = float(row["i"]), float(row["baseline_dominance"])
    initial = tuple(float(row[key]) for key in RESTORE_STATE_FIELDS)
    ramp = fraction * baseline
    inputs = (drive, drive)
    if ramp > 0:
        absent = float(row["absent_input"])

        def ramped_inputs(time):
            return drive, absent + (drive - absent) * min(time / ramp, 1)

        inputs = ramped_inputs

    trace = checked_trajectory(model, params, inputs, initial, target, solver)
    events = detect_switches(trace.t, trace.u, trace.dense)
    switches = events.t[events.side == 2]
    latency = float(switches[0]) if len(switches) else None
    at_full = trace.dense(ramp)
    result = dict(model=name, target_period=target, i=drive, baseline_dominance=baseline,
                  onset_fraction=float(row["onset_fraction"]), withdrawal_fraction=float(row["withdrawal_fraction"]),
                  withdrawal_time=float(row["withdrawal_time"]), ramp_fraction=fraction, ramp_time=ramp,
                  time_from_start=latency, time_from_full=None, from_start_normalized=None,
                  from_full_normalized=None, event="no_switch_in_window",
                  activity_a_at_full=at_full[0], activity_b_at_full=at_full[1])
    if latency is not None:
        # Signed time is negative when A loses dominance before B is fully restored.
        result.update(event="during_ramp" if latency < ramp else "after_full",
                      time_from_full=latency - ramp, from_start_normalized=latency / baseline,
                      from_full_normalized=(latency - ramp) / baseline)
    return result


def compare_results(reference, rows, finer):
    previous = {(r["model"], int(r["target_period"]), float(r["withdrawal_fraction"])): float(r["remaining"])
                for r in reference}
    max_change = max_step_difference = 0
    for row, fine in zip(rows, finer, strict=True):
        key = row["model"], row["target_period"], row["withdrawal_fraction"]
        baseline = previous[key]
        latency = row["time_from_start"]
        if row["event"] != fine["event"]:
            raise RuntimeError(f"Step refinement changed the event classification at {key}")
        if row["ramp_fraction"] == 0:
            if latency is None:
                raise RuntimeError(f"Instantaneous recovery did not reproduce the reference event at {key}")
            max_step_difference = max(max_step_difference, abs(latency - baseline))
        if latency is not None:
            max_change = max(max_change, abs(row["from_start_normalized"] - fine["from_start_normalized"]))
        row["instant_time"] = baseline
        row["gain_from_start_normalized"] = None if latency is None else (latency - baseline) / row["baseline_dominance"]
        row["gain_from_full_normalized"] = None if latency is None else (row["time_from_full"] - baseline) / row["baseline_dominance"]
    if max_step_difference > 1e-6 or max_change > .001:
        raise RuntimeError("Instantaneous recovery or solver refinement did not agree with the controls")
    return max_step_difference, max_change


def plot_restoration(rows, human, output):
    reference = defaultdict(list)
    for row in human:
        if row["study"] == "Kang2010_3":
            reference[row["level"]].append(row["normalized_duration"])

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), sharey=True, layout="constrained")
    for ax, level in zip(axes, WITHDRAWAL_LEVELS):
        means = reference[level]
        ax.axhspan(min(means), max(means), color="#717680", alpha=.16, label="Range of 3 human condition means")
        ax.axhline(0, color="#717680", lw=.8)
        for name, color, marker in zip(SETUPS, COLORS, ("o", "s")):
            points = [r for r in rows if r["model"] == name and r["target_period"] == TARGET_PERIOD
                      and r["withdrawal_fraction"] == level]
            x = [r["ramp_fraction"] for r in points]
            ax.plot(x, [r["from_start_normalized"] for r in points], color=color, marker=marker, label=name)
            ax.plot(x, [r["from_full_normalized"] for r in points], color=color, ls="--")
        ax.set_title(f"Withdrawal: {level:.0%}")
        ax.set_xticks((0, .05, .10, .20))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Time to switch / baseline dominance duration")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[1:] + handles[:1], labels[1:] + labels[:1],
               loc="outside upper center", ncols=3, frameon=False)
    fig.supxlabel("Recovery duration / baseline dominance duration\nSolid: from recovery onset     Dashed: from full restoration")
    fig.savefig(output / "restoration_speed.png", dpi=170)
    plt.close(fig)


def main():
    args = options("psychophysics", parallel=True)
    source = [r for r in read_csv(SOURCE) if float(r["onset_fraction"]) == 0
              and float(r["withdrawal_fraction"]) in WITHDRAWAL_LEVELS]
    if len(source) != len(SETUPS) * 3 * len(WITHDRAWAL_LEVELS) or any(r["status"] != "switch_observed" for r in source):
        raise ValueError("Run the baseline withdrawal experiment before comparing restoration speeds")
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = list(executor.map(restoration_case, ((r, f, TIGHT_SOLVER) for r in source for f in RAMP_FRACTIONS)))
        finer = list(executor.map(restoration_case, ((r, f, FINE_SOLVER) for r in source for f in RAMP_FRACTIONS)))
    instant_error, refinement = compare_results(source, rows, finer)
    write_csv(args.out / "restoration_speed.csv", rows)
    plot_restoration(rows, human_reference(), args.out)
    write_json(args.out / "restoration_settings.json", dict(
        source=str(SOURCE.relative_to(ROOT).as_posix()),
        human_reference="Kang and Blake (2010), Fig. 3A-C, doi:10.3758/APP.72.1.179",
        stimulus="A stays constant; effective B input returns linearly from the withdrawal value",
        baseline_periods=sorted({r["target_period"] for r in rows}),
        ramp_fractions=RAMP_FRACTIONS, withdrawal_fractions=WITHDRAWAL_LEVELS,
        cases=len(rows), solver=asdict(TIGHT_SOLVER), refinement_solver=asdict(FINE_SOLVER),
        instantaneous_control_max_error=instant_error, max_normalized_solver_difference=refinement))
    print(f"{len(rows)} recovery conditions. Instantaneous control error {instant_error:.3g} time units; "
          f"maximum normalized change under refinement {refinement:.3g}.")


if __name__ == "__main__":
    main()
