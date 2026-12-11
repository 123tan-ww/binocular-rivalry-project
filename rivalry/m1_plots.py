"""Reproduction figures and numerical acceptance checks for M1."""

from collections import Counter
from itertools import groupby

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .adaptation import Parameters, hopf_reference
from .metrics import detect_switches


COLORS = {0.41: "#28786a", 0.9: "#9a551f", 1.1: "#31568d"}
LINE_COLORS = ("#31568d", "#ba6240")
STYLE = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
         "figure.dpi": 140, "axes.labelcolor": "#263748", "text.color": "#263748"}


def plot_examples(traces, output):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(traces), 2, figsize=(11, 9), layout="constrained")
        fig.suptitle(r"Adaptation-LC dynamics at $\beta=1.1$", fontsize=16)
        for (example, row, trace), (fast, slow) in zip(traces, axes):
            if row["state"] == "OSC":
                end = trace.t[-1]
                start = end - 2 * row["period"]
                time = np.linspace(start, end, 1101)
                state = trace.dense(time).T
                switches = detect_switches(time, state[:, :2], trace.dense)
                for event in switches.t:
                    for ax in (fast, slow):
                        ax.axvline(event - start, color="#b3beca", lw=0.7, ls=":")
            else:
                start = 0
                mask = trace.t <= 500
                time, state = trace.t[mask], trace.state[mask]
            for side, color in enumerate(LINE_COLORS):
                fast.plot(time - start, state[:, side], color=color, lw=1.6, label=f"Population {side + 1}")
                slow.plot(time - start, state[:, side + 2], color=color, lw=1.6)
            fast.set_ylabel(f"I = {example['i']:.2f}\n{example['label']}")
            for ax in (fast, slow):
                ax.set_ylim(-.025, 1.025)
                ax.set_yticks((0, .5, 1))
                ax.grid(axis="y", alpha=.2)
        axes[0, 0].set_title("Population activity")
        axes[0, 1].set_title("Slow adaptation")
        axes[0, 0].legend(loc="upper right", ncol=2, frameon=False, fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel("Elapsed time in displayed window (model units)")
        fig.savefig(output / "five_trajectories.png", dpi=170)
        plt.close(fig)


def plot_sweep(sweep, markers, config, output):
    with plt.rc_context(STYLE):
        fig, (ax, weak) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.8, 1]},
                                      layout="constrained")
        fig.suptitle("Reproduction of Shpiro et al. (2007), Figure 5B", fontsize=16)
        for beta, points in groupby(sweep, key=lambda row: row["beta"]):
            color = COLORS[beta]
            shown_label = False
            for state, group in groupby(points, key=lambda row: row["state"]):
                section = list(group)
                x = [row["i1"] for row in section]
                if state == "WTA":
                    ax.plot(x, [13] * len(x), color=color, lw=3, marker="|", ms=4,
                            label="Stable WTA (state marker)")
                elif state == "UNRESOLVED":
                    ax.scatter(x, [4] * len(x), color=color, marker="x", s=12)
                elif state == "OSC":
                    y = [row["period"] for row in section]
                    targets = (ax, weak) if beta == .41 else (ax,)
                    label = None if shown_label else rf"$\beta={beta:g}$"
                    for target in targets:
                        target.plot(x, y, color=color, marker=".", ms=2, lw=1.65, label=label)
                    shown_label = True

        for beta in config["slice_beta"]:
            values = [m for m in markers if m["beta"] == beta]
            ax.scatter([m["i"] for m in values], [m["figure_period"] for m in values], s=26,
                       marker={.41: "o", .9: "^", 1.1: "s"}[beta], facecolors="none",
                       edgecolors=COLORS[beta], zorder=5)
        longest = max((r["period"] for r in sweep if r["state"] == "OSC"), default=600)
        ax.set(xlim=(0, 2), ylim=(0, longest * 1.14), title="Period versus equal drive",
               xlabel=r"Common drive $I_1=I_2$", ylabel="Full period T (model units)")
        ax.legend(loc="upper right", frameon=False, fontsize=9)
        ax.text(.01, .97, "Open markers digitized from the paper", transform=ax.transAxes, va="top", fontsize=8)
        ax.text(.01, .92, "Crosses near the baseline mark unresolved points", transform=ax.transAxes, va="top", fontsize=8)
        low, high, period = hopf_reference(Parameters(.41, **config["model"]))
        weak.axvline(low, color="#9aa5b1", lw=1, ls="--")
        weak.axvline(high, color="#9aa5b1", lw=1, ls="--", label="Local Hopf reference")
        weak.axhline(period, color="#9aa5b1", lw=.75, ls=":")
        weak.set(xlim=(.565, .745), title=r"Weak-inhibition detail, $\beta=0.41$",
                 xlabel=r"Common drive $I_1=I_2$", ylabel="Full period T (model units)")
        weak.legend(loc="lower center", frameon=False, fontsize=8)
        for target in (ax, weak):
            target.grid(alpha=.18)
        fig.savefig(output / "figure5b_reproduction.png", dpi=170)
        plt.close(fig)


def summarize_validation(sweep, probes, markers, precision, config):
    labels = {0.41: ["SIM_LOW", "OSC", "SIM_HIGH"], 0.9: ["SIM_LOW", "OSC", "SIM_HIGH"],
              1.1: ["SIM_LOW", "OSC", "WTA", "OSC", "SIM_HIGH"]}
    validation = {"slice_summary": [], "sweep_points": len(sweep)}
    topology_pass = True
    for beta, sliced in groupby(sweep, key=lambda row: row["beta"]):
        rows = list(sliced)
        counts = Counter(row["state"] for row in rows)
        resolved = [r for r in rows if r["state"] != "UNRESOLVED"]
        spans = []
        for state, run in groupby(resolved, key=lambda row: row["state"]):
            points = list(run)
            spans.append({"state": state, "min_i": points[0]["i1"], "max_i": points[-1]["i1"]})
        topology_pass &= [span["state"] for span in spans] == labels[beta]
        oscillations = [r for r in rows if r["state"] == "OSC"]
        if oscillations:
            peak = max(oscillations, key=lambda r: r["period"])
            center = 2 * config["model"]["theta"] + beta + config["model"]["g"]
            reference = hopf_reference(Parameters(beta, **config["model"]))
            branch_slopes = []
            for span in spans:
                if span["state"] == "OSC":
                    branch = [r for r in oscillations if span["min_i"] <= r["i1"] <= span["max_i"]]
                    branch_slopes.append(float(branch[-1]["period"] - branch[0]["period"]))
            if beta == 1.1:
                topology_pass &= len(branch_slopes) == 2 and branch_slopes[0] > 0 > branch_slopes[-1]
            else:
                topology_pass &= abs(peak["i1"] - center / 2) <= .01
        else:
            peak, reference = {}, None
            topology_pass = False
        validation["slice_summary"].append({"beta": beta, "counts": dict(counts), "observed_spans": spans,
            "peak_i": peak.get("i1"), "peak_period": peak.get("period"), "hopf_reference": reference,
            "unresolved_i": [r["i1"] for r in rows if r["state"] == "UNRESOLVED"]})

    weak = {r["i"]: r for r in precision if r["beta"] == .41 and "tight_period" in r}
    increases = [weak[high]["tight_period"] - weak[low]["tight_period"]
                 for low, high in ((.60, .62), (.62, .635), (.635, .655),
                                   (.71, .69), (.69, .675), (.675, .655)) if low in weak and high in weak]
    weak_error = max((r["abs_period_error"] for r in weak.values()), default=0)
    osc_checks = [r for r in precision if "rel_period_error" in r]
    mirror_states = {"SIM_LOW": "SIM_HIGH", "SIM_HIGH": "SIM_LOW", "SIM_MID": "SIM_MID",
                     "OSC": "OSC", "WTA": "WTA"}
    validation.update(topology_pass=bool(topology_pass), figure_anchors_passed=sum(m["pass"] for m in markers),
        figure_anchors_total=len(markers), boundary_probe_count=len(probes),
        weak_side_increments=increases, weak_period_numerical_error=weak_error,
        precision_labels_changed=[(r["beta"], r["i"]) for r in precision if not r["same_state"]],
        mirror_label_mismatches=[(r["beta"], r["i"]) for r in precision
                                 if r["tight_state"] in mirror_states
                                 and r["mirror_state"] != mirror_states[r["tight_state"]]],
        max_relative_period_change=max((r["rel_period_error"] for r in osc_checks), default=None),
        max_mirror_period_change=max((r["mirror_rel_period_error"] for r in osc_checks), default=None),
        max_activity_extrema_change=max((r["extrema_error"] for r in osc_checks), default=None))
    # Points unresolved at either solver tolerance are reported separately from verified interiors.
    validation["precision_interior_pass"] = (bool(osc_checks) and
        validation["max_relative_period_change"] <= .01 and validation["max_mirror_period_change"] <= .005 and
        validation["max_activity_extrema_change"] <= .005 and not validation["mirror_label_mismatches"]
        and all(r["same_state"] for r in precision
            if "UNRESOLVED" not in (r["state"], r["tight_state"])))
    validation["weak_nonmonotonic_pass"] = len(increases) == 6 and min(increases) > 5 * weak_error
    validation["pass"] = (validation["topology_pass"] and all(m["pass"] for m in markers) and
                          validation["weak_nonmonotonic_pass"] and validation["precision_interior_pass"])
    return validation
