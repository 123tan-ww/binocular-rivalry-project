"""Compare loss of A's exclusive percept with the earlier activity-crossing measure."""

from dataclasses import asdict

import numpy as np

from .common import ROOT, options, read_csv, write_csv, write_json
from .m4 import SETUPS, TIGHT_SOLVER
from .psychophysics import WITHDRAWAL_FRACTIONS, checked_trajectory, human_reference
from .restoration import FINE_SOLVER, RESTORE_STATE_FIELDS, SOURCE
from .readout_plot import plot_readout
from rivalry.metrics import detect_switches


EXCLUSIVE_RATIO = 2.0  # Marx et al. (2015), Analysis of modeling data.


def a_boundaries(trace, ratio):
    """Direction 1 enters A's region and direction 2 leaves it."""
    weights = np.array([1., ratio])
    return detect_switches(trace.t, trace.u * weights, lambda t: trace.dense(t)[:2] * weights)


def first_exit(trace, ratio, *, starts_in_region):
    events = a_boundaries(trace, ratio)
    # Integration can start exactly on the upward boundary.
    valid = events.t > 1e-7
    directions = events.side[valid]
    expected = [2] if starts_in_region else [1, 2]
    if list(directions[:len(expected)]) != expected:
        raise RuntimeError(f"Could not identify the current A episode at ratio {ratio}")
    return float(events.t[valid][len(expected) - 1])


def compare_conditions(source, human, solver):
    rows = []
    for (target, name), cases in sorted(source.items()):
        base = cases[0]
        model, params, _, _ = SETUPS[name]
        drive = float(base["i"])
        equal = (drive, drive)
        old_d0 = float(base["baseline_dominance"])
        origin = [float(base[key]) for key in RESTORE_STATE_FIELDS]

        def trace(inputs, initial, duration):
            return checked_trajectory(model, params, inputs, initial, duration, solver)

        # At zero withdrawal the saved state is the settled orbit at A's upward crossing.
        orbit = trace(equal, origin, target)
        boundaries = a_boundaries(orbit, EXCLUSIVE_RATIO)
        if list(boundaries.side[:2]) != [1, 2]:
            raise RuntimeError(f"No complete A-exclusive baseline at {name}, T={target}")
        onset, end = map(float, boundaries.t[:2])
        exclusive_d0 = end - onset
        trigger = orbit.dense(onset)
        if not 0 < onset < end < old_d0:
            raise RuntimeError("A-exclusive baseline must lie inside the original dominance episode")

        for level in WITHDRAWAL_FRACTIONS:
            case = cases[level]
            restored = [float(case[key]) for key in RESTORE_STATE_FIELDS]
            fixed_trace = trace(equal, restored, target)
            if level and restored[0] <= EXCLUSIVE_RATIO * restored[1]:
                raise RuntimeError("Original withdrawal did not return with A exclusive")
            old_loss = first_exit(fixed_trace, 1, starts_in_region=True)
            fixed_loss = first_exit(fixed_trace, EXCLUSIVE_RATIO, starts_in_region=level > 0)
            if abs(old_loss - float(case["remaining"])) > 1e-6 or fixed_loss > old_loss:
                raise RuntimeError("Crossing control or order of events differs on the saved trajectory")

            pause = level * exclusive_d0
            state = trigger
            if pause:
                gap = trace((drive, 0), trigger, pause)
                if np.any(gap.u[1:, 0] <= EXCLUSIVE_RATIO * gap.u[1:, 1]):
                    raise RuntimeError("A lost exclusivity during the recalibrated withdrawal")
                state = gap.state[-1]
            recovery = trace(equal, state, target)
            exclusive_loss = first_exit(recovery, EXCLUSIVE_RATIO, starts_in_region=True)
            new_ratio = exclusive_loss / exclusive_d0
            if not level and abs(new_ratio - 1) > 1e-7:
                raise RuntimeError("Zero withdrawal did not reproduce the exclusive baseline")

            old_ratio = old_loss / old_d0
            fixed_ratio = fixed_loss / old_d0
            ref = human[level]["counterphase"]
            row = dict(model=name, target_period=target, i=drive, withdrawal_fraction=level,
                       crossing_baseline=old_d0, exclusive_onset_after_crossing=onset,
                       exclusive_baseline=exclusive_d0, original_withdrawal=float(case["withdrawal_time"]),
                       exclusive_withdrawal=pause, crossing_loss=old_loss,
                       endpoint_only_loss=fixed_loss, exclusive_loss=exclusive_loss,
                       crossing_normalized=old_ratio, endpoint_only_normalized=fixed_ratio,
                       exclusive_normalized=new_ratio,
                       human_counterphase=ref, human_flicker=human[level]["flicker"],
                       human_composite=human[level]["composite"])
            for label, value in (("crossing", old_ratio), ("endpoint_only", fixed_ratio),
                                 ("exclusive", new_ratio)):
                row[label + "_minus_human_pp"] = 100 * (value - ref)
            row["absolute_error_change_pp"] = 100 * (abs(new_ratio - ref) - abs(old_ratio - ref))
            rows.append(row)
    return rows


def main():
    args = options("psychophysics")
    source = {}
    for row in read_csv(SOURCE):
        if float(row["onset_fraction"]) != 0:
            continue
        key = (int(row["target_period"]), row["model"])
        level = float(row["withdrawal_fraction"])
        cases = source.setdefault(key, {})
        if level in cases or row["status"] != "switch_observed":
            raise ValueError(f"Invalid source condition: {key}, {level}")
        cases[level] = row
    expected = {(t, name) for t in (250, 300, 350) for name in SETUPS}
    if source.keys() != expected or any(set(c) != set(WITHDRAWAL_FRACTIONS) for c in source.values()):
        raise ValueError("Missing matched withdrawal conditions")
    human = {}
    for row in human_reference():
        if row["study"] == "Kang2010_3":
            human.setdefault(row["level"], {})[row["series"]] = row["normalized_duration"]
    rows = compare_conditions(source, human, TIGHT_SOLVER)
    finer = compare_conditions(source, human, FINE_SOLVER)
    measures = ("crossing_normalized", "endpoint_only_normalized", "exclusive_normalized")
    max_change = max(abs(r[m] - f[m]) for r, f in zip(rows, finer, strict=True) for m in measures)
    if max_change > 1e-6:
        raise RuntimeError("Remaining durations changed under step refinement")
    write_csv(args.out / "readout_comparison.csv", rows)
    plot_readout(rows, args.out)
    write_json(args.out / "readout_settings.json", dict(
        source=str(SOURCE.relative_to(ROOT).as_posix()), protocol="instantaneous restoration; phase 0",
        human_source="Kang & Blake (2010), Methods pp. 181-182, Fig. 1 and Fig. 3A-C",
        readout_source="Marx et al. (2015), Analysis of modeling data, doi:10.1111/nyas.12575",
        exclusive_activity_ratio=EXCLUSIVE_RATIO, time_unit="model units",
        endpoint_only="Original trigger, duration and denominator; change only the endpoint",
        exclusive="Trigger and release at the 2:1 boundary; scale withdrawal and latency by exclusive baseline",
        conditions=len(rows), solver=asdict(TIGHT_SOLVER), finer_solver=asdict(FINE_SOLVER),
        max_change_normalized=max_change))
    print(f"{len(rows)} conditions; maximum normalized difference after refinement {max_change:.3g}")


if __name__ == "__main__":
    main()
