"""M2: pre-switch trajectories, ablations, and the deterministic state map."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import groupby

import numpy as np

from run_m1 import evaluate, make_job, run_point
from .common import ROOT, options, read_csv, settings, state_counts, write_csv, write_json

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch


def mechanism(output):
    data = np.loadtxt(ROOT / "results/m1/example_trajectories.csv", delimiter=",", skiprows=1)
    events = read_csv(ROOT / "results/m1/example_switches.csv")
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6), sharex=True, sharey=True, layout="constrained")
    for i, (drive, mechanism_name) in enumerate(((0.5, "Release"), (1.5, "Escape"))):
        trace = data[data[:, 0] == drive]
        switches = [row for row in events if float(row["i"]) == drive]
        for j, event in enumerate(switches[-3:-1], start=len(switches)-3):
            crossing = float(event["time"])
            duration = crossing - float(switches[j - 1]["time"])
            rising = int(event["new_side"]) - 1
            falling = 1 - rising
            relative = np.linspace(-0.65, 0.16, 350)
            activity = [np.interp(crossing + relative * duration, trace[:, 3], trace[:, column])
                        for column in range(4, 8)]
            for c, side in enumerate((falling, rising)):
                color = ("#31568d", "#b64a39")[c]
                axes[i, 0].plot(relative, activity[side], color=color, alpha=(1 if j == len(switches)-3 else .3))
                axes[i, 1].plot(relative, activity[side + 2], color=color, alpha=(1 if j == len(switches)-3 else .3))

            left, right = crossing + np.array([-.25, -.05]) * duration
            before = [np.interp([left, right], trace[:, 3], trace[:, 4 + side]) for side in (falling, rising)]
            decline = float(before[0][0] - before[0][1])
            rise = float(before[1][1] - before[1][0])
            rows.append(dict(i=drive, example=mechanism_name, switch_time=crossing,
                             former_dominant=falling + 1, former_suppressed=rising + 1,
                             previous_dominance=duration, activity_drop=decline, activity_rise=rise,
                             earlier_change="dominant_drop" if decline > rise else "suppressed_rise"))
        for ax in axes[i]:
            ax.axvline(0, color="#526475", ls=":", lw=1)
            ax.axvspan(-.25, -.05, color="#9eacbc", alpha=.17)
            ax.set_ylim(-.02, 1.02)
            ax.grid(alpha=.16)
        axes[i, 0].set_ylabel(f"{mechanism_name} example\nI = {drive:.2f}")
    axes[0, 0].set_title("Activity")
    axes[0, 1].set_title("Adaptation")
    for ax in axes[-1]:
        ax.set_xlabel("Time relative to switch / preceding dominance duration")
    fig.legend([Patch(color="#31568d"), Patch(color="#b64a39"), Patch(color="#9eacbc", alpha=.35)],
               ["Former dominant", "Former suppressed", "Pre-switch measurement window"],
               loc="outside upper center", ncols=3, frameon=False)
    fig.savefig(output / "switch_mechanisms.png", dpi=170)
    plt.close(fig)
    write_csv(output / "pre_switch_changes.csv", rows)
    return rows


def ablations(config, output):
    results = []
    for drive in (.5, 1.5):
        job = make_job(config, "baseline", 1.1, drive)
        for label, changed in (("baseline", {}), ("no_adaptation", {"g": 0}),
                               ("no_inhibition", {"beta": 0})):
            results.append(run_point(replace(job, suite=label, params=replace(job.params, **changed))))
    write_csv(output / "ablations.csv", results)
    if [r["state"] for r in results if r["suite"] == "baseline"] != ["OSC", "OSC"]:
        raise RuntimeError("The two M1 reference cases must reproduce periodic alternation.")
    return results


def refine_jobs(config, rows):
    targets = []
    # Midpoints of adjacent different states, including transitions involving unresolved points.
    for beta, group in groupby(rows, key=lambda row: row["beta"]):
        points = list(group)
        for left, right in zip(points[:-1], points[1:]):
            if left["state"] != right["state"]:
                drive = round((left["i1"] + right["i1"]) / 2, 5)
                targets.append(make_job(config, "boundary", beta, drive))
    return targets


def plot_map(coarse, refined, output):
    names = ["SIM_LOW", "OSC", "WTA", "SIM_HIGH", "SIM_MID", "UNRESOLVED", "FAILED"]
    colors = ["#c4dce9", "#378176", "#b95942", "#f3ddb0", "#d5cfe0", "#555d69", "#171717"]
    lookup = {name: i for i, name in enumerate(names)}
    grid = np.array([lookup[r["state"]] for r in coarse]).reshape(35, 41)
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-.5, len(names)+.5), cmap.N)
    fig, ax = plt.subplots(figsize=(9.3, 5.4), layout="constrained")
    ax.imshow(grid, origin="lower", interpolation="nearest", extent=(-.025, 2.025, .3375, 1.2125),
              aspect="auto", cmap=cmap, norm=norm)
    ax.scatter([r["i1"] for r in refined], [r["beta"] for r in refined],
               c=[lookup[r["state"]] for r in refined], edgecolors="#333333", linewidths=.35,
               s=10, cmap=cmap, norm=norm)
    ax.scatter([.5, 1.5], [1.1, 1.1], marker="*", s=100, color="white", edgecolors="#282828")
    ax.set(xlabel="Common drive I", ylabel="Mutual inhibition β", xlim=(0, 2), ylim=(.35, 1.20),
           title="Adaptation-LC with equal drive and zero noise")
    present = set(grid.ravel()) | {lookup[r["state"]] for r in refined}
    labels = ["Low coactivity", "Alternation", "Winner-take-all", "High coactivity",
              "Intermediate coactivity", "Unresolved", "Failed"]
    ax.legend(handles=[Patch(color=colors[i], label=labels[i]) for i in range(len(names)) if i in present],
              loc="upper center", bbox_to_anchor=(.5, -.13), ncols=3, frameon=False)
    fig.savefig(output / "state_map.png", dpi=175)
    plt.close(fig)


def boundary_intervals(rows):
    intervals = []
    for beta, group in groupby(rows, key=lambda row: row["beta"]):
        points = list(group)
        for left, right in zip(points[:-1], points[1:]):
            if left["state"] != right["state"]:
                intervals.append(dict(beta=beta, i_left=left["i1"], i_right=right["i1"],
                                      state_left=left["state"], state_right=right["state"]))
    return intervals


def check_m1(coarse):
    old = {(float(r["beta"]), float(r["i1"])): r["state"]
           for r in read_csv(ROOT / "results/m1/sweep.csv")}
    checks = []
    # The planned grid includes 0.9 and 1.1; 0.41 is verified with its own published slice.
    for row in coarse:
        key = (row["beta"], row["i1"])
        if key in old:
            checks.append(dict(beta=key[0], i=key[1], m1_state=old[key], m2_state=row["state"]))
    return checks


def main():
    args = options("m2", parallel=True)
    config = settings()
    observations = mechanism(args.out)
    comparisons = ablations(config, args.out)
    jobs = [make_job(config, "grid", beta / 1000, drive / 1000)
            for beta in range(350, 1201, 25) for drive in range(0, 2001, 50)]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        coarse = evaluate(executor, jobs, "M2 coarse map")
        write_csv(args.out / "coarse_grid.csv", coarse)
        refined = evaluate(executor, refine_jobs(config, coarse), "M2 boundary midpoints")
    full = sorted(coarse + refined, key=lambda row: (row["beta"], row["i1"]))
    write_csv(args.out / "state_grid.csv", full)
    write_csv(args.out / "boundary_intervals.csv", boundary_intervals(full))
    checks = check_m1(coarse)
    write_csv(args.out / "m1_slice_check.csv", checks)
    plot_map(coarse, refined, args.out)
    result = dict(coarse_points=len(coarse), midpoint_points=len(refined), states=state_counts(full),
                  matching_m1_points=sum(r["m1_state"] == r["m2_state"] for r in checks),
                  m1_points=len(checks), ablation_states=[r["state"] for r in comparisons],
                  pre_switch_patterns=[r["earlier_change"] for r in observations],
                  measurement_window=[-.25, -.05], m1_config=config["model"])
    write_json(args.out / "summary.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
