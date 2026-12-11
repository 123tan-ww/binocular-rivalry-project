"""M4: Depression-LC reproduction and response to matched input imbalance."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import groupby

import numpy as np
from scipy.optimize import brentq

from .common import BOOTSTRAP, ROOT, options, read_csv, state_counts, write_csv, write_json
from rivalry import adaptation, depression
from rivalry.integration import SolverOptions
from rivalry.metrics import classify_dynamics, detect_switches

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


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
    inputs = (drive+bias, drive-bias)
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
    # Pixel coordinates from PDF p. 22, cropped (150, 56, 285, 211) at 6 pixels per PDF point.
    # The shared horizontal scale is printed in panel B.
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
    """Apply a bias from two phases of each established baseline orbit."""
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
    """Check whether the response depends on the matched period selected for the comparison."""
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


def relative_period_sensitivity(absolute_rows, reference_rows, output, workers):
    """Reuse the matched baselines at T=250 and T=350 and apply percentage offsets."""
    baselines = [r for r in absolute_rows if float(r["bias"]) == 0]
    shifts = (*(-r for r in reversed(RELATIVE_BIASES[1:])), *RELATIVE_BIASES)
    jobs = [(int(r["target_period"]), r["model"], float(r["i"]), shift)
            for r in baselines for shift in shifts]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(relative_target_case, jobs))
    for target, group in groupby(rows, key=lambda r: r["target_period"]):
        check_bias_symmetry(list(group), relative=True, target=target)
    reference = [dict(r, target_period=TARGET_PERIOD, relative_bias=float(r["relative_bias"]))
                 for r in reference_rows]
    write_csv(output / "relative_period_sensitivity.csv", rows)
    plot_relative_states(rows + reference, output)
    return rows


def plot_relative_states(rows, output):
    labels = {"OSC": "Alternation", "ASYM_STEADY": "Stable winner", "UNRESOLVED": "Unresolved"}
    colors = ["#b7ded6", "#eac6ae", "#d8dce5"]
    index = {label: i for i, label in enumerate(labels)}
    targets = sorted({r["target_period"] for r in rows})
    plotted = [(target, name) for target in targets for name in SETUPS]
    positive = {(r["target_period"], r["model"], r["relative_bias"]): r["state"] for r in rows
                if r["relative_bias"] >= 0}
    grid = [[index[positive[target, name, bias]] for bias in RELATIVE_BIASES] for target, name in plotted]
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    ax.imshow(grid, cmap=ListedColormap(colors), vmin=-.5, vmax=2.5, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(RELATIVE_BIASES)), [f"{r:.2%}" for r in RELATIVE_BIASES])
    ax.set_yticks(range(len(plotted)), [f"T = {target}   {name}" for target, name in plotted])
    ax.set(xlabel="Relative input bias δ / I", title="Post-bias states at three matched baseline periods")
    ax.set_xticks(np.arange(-.5, len(RELATIVE_BIASES)), minor=True)
    ax.grid(which="minor", axis="x", color="white", lw=1.2)
    for y in np.arange(1.5, len(plotted), 2):
        ax.axhline(y, color="white", lw=3)
    ax.tick_params(length=0, which="both")
    ax.legend(handles=[Patch(facecolor=colors[i], label=label) for i, label in enumerate(labels.values())
                       if any(i in row for row in grid)], loc="upper center", bbox_to_anchor=(.5, -.18),
              ncol=3, frameon=False)
    fig.savefig(output / "relative_period_sensitivity.png", dpi=170)
    plt.close(fig)


def comparison_plot(adapt, depress, checks, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    cases = [(adapt, "Adaptation-LC", "β=1.10, θ=0.20, τ=100", "#3d688f"),
             (depress, "Depression-LC", "β=0.60, θ=0.10, τ=150", "#b35d38")]
    for ax, (sweep, name, parameters, color) in zip(axes, cases):
        has_wta = False
        for state, group in groupby(sweep, key=lambda row: row["state"]):
            points = list(group)
            x = [r["i"] for r in points]
            if state == "OSC":
                ax.plot(x, [r["period"] for r in points], ".-", color=color, ms=3)
            elif state == "WTA":
                ax.plot(x, np.full(len(x), 34), "s", color=color, ms=3, label=None if has_wta else "WTA")
                has_wta = True
            elif state == "UNRESOLVED":
                ax.scatter(x, np.full(len(x), 10), color="#656565", marker="x", s=12)
        if name == "Depression-LC":
            ax.scatter([r["i"] for r in checks], [r["figure_period"] for r in checks], marker="s",
                       facecolors="none", edgecolors="#303030", s=30, label="Figure 4A estimates")
        ax.set(title=f"{name}\n{parameters}", xlabel="Common drive I", ylim=(0, None))
        ax.grid(alpha=.2)
        ax.legend(loc="upper right", frameon=False, fontsize=8)
    axes[0].set_ylabel("Full period (model units)")
    fig.savefig(output / "models_equal_drive.png", dpi=170)
    plt.close(fig)


def bias_plot(rows, output, *, relative=False):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1), layout="constrained")
    key = "relative_bias" if relative else "bias"
    scale = 100 if relative else 1
    for index, (name, color) in enumerate((("Adaptation-LC", "#3d688f"), ("Depression-LC", "#b35d38"))):
        series = sorted((r for r in rows if r["model"] == name), key=lambda r: r[key])
        x = [scale * r[key] for r in series]
        axes[0].plot(x, [r.get("dominance_contrast", np.nan) for r in series], ".-", color=color, label=name)
        axes[1].plot(x, [r.get("period", np.nan) for r in series], ".-", color=color)
        for state, marker, label in (("ASYM_STEADY", "x", "stable winner"), ("UNRESOLVED", "+", "unresolved")):
            marked = [scale * r[key] for r in series if r["state"] == state]
            if marked:
                axes[0].plot(marked, [.025 + .035*index] * len(marked), marker, color=color,
                             transform=axes[0].get_xaxis_transform(), label=f"{name}: {label}")
    axes[0].axhline(0, color="#777777", ls=":", lw=1)
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo - .18 * (hi - lo), hi)
    axes[0].axhspan(axes[0].get_ylim()[0], lo, color="#e5e8ed", alpha=.44, zorder=0)
    axes[0].set_ylabel("Dominance contrast (D₁ − D₂) / (D₁ + D₂)")
    axes[1].set_ylabel("Full period (model units)")
    limit = 1.06 * scale * max(abs(r[key]) for r in rows)
    for ax in axes:
        ax.set_xlabel("Relative bias δ / I (%)" if relative else "Bias δ added to I₁ and subtracted from I₂")
        ax.set_xticks((-2, -1, 0, 1, 2) if relative else (-.02, -.01, 0, .01, .02))
        ax.set_xlim(-limit, limit)
        ax.grid(alpha=.2)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("Matched baseline period: 300 model time units")
    filename = "matched_period_relative_bias.png" if relative else "matched_period_bias.png"
    fig.savefig(output / filename, dpi=170)
    plt.close(fig)


def main():
    args = options("m4", parallel=True)
    adapt = [dict(i=float(r["i1"]), state=r["state"], period=float(r["period"]) if r["period"] else None)
             for r in read_csv(ROOT / "results/m1/sweep.csv") if float(r["beta"]) == 1.1]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        depress = list(executor.map(depression_point, (i/1000 for i in range(0, 651, 5))))
        write_csv(args.out / "depression_sweep.csv", depress)
        checks = confirm_figure4a(executor, args.out)

    stable = [s for s, _ in groupby(r["state"] for r in depress if r["state"] != "UNRESOLVED")]
    if stable != ["SIM_LOW", "OSC", "WTA", "OSC", "SIM_HIGH"]:
        raise RuntimeError(f"Unexpected Depression-LC state sequence: {stable}")
    print("M4 Figure 4A state sequence confirmed", flush=True)
    mid = simulate_case("Depression-LC", .30, initial=(.4, .6, 1, 1), tight=True)
    regular = simulate_case("Depression-LC", .30, tight=True)
    write_csv(args.out / "wta_initial_conditions.csv", [regular, mid])
    assert regular["state"] == mid["state"] == "WTA" and regular["winner"] != mid["winner"]

    curves = (("Adaptation-LC", adapt), ("Depression-LC", depress))
    matched = {name: match_period(name, sweep) for name, sweep in curves}
    rows = bias_response(matched, args.out)
    relative_rows = bias_response(matched, args.out, relative=True)
    phases = phase_probes(matched, args.out)
    comparison_plot(adapt, depress, checks, args.out)
    bias_plot(rows, args.out)
    bias_plot(relative_rows, args.out, relative=True)
    absolute_sensitivity = target_sensitivity(curves, args.out)
    relative_period_sensitivity(absolute_sensitivity, relative_rows, args.out, args.workers)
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
    print(result, flush=True)


if __name__ == "__main__":
    main()
