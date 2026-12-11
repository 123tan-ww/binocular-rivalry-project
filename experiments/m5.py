"""M5: equal-drive switch-rate trends obtained from the M1 curves."""

from itertools import groupby

from .common import ROOT, options, read_csv, write_csv, write_json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


BETAS = (.9, 1.1)
TREND_TOLERANCE = 5e-5
COLORS = {"faster": "#317b71", "slower": "#be6539", "near_flat": "#566678"}


def direction(left, right):
    change = (right["switches_per_unit"] - left["switches_per_unit"]) / left["switches_per_unit"]
    if abs(change) <= TREND_TOLERANCE:
        return "near_flat"
    return "faster" if change > 0 else "slower"


def main():
    args = options("m5")
    source = read_csv(ROOT / "results/m1/sweep.csv")
    table = []
    for r in source:
        beta, drive = float(r["beta"]), float(r["i1"])
        if beta not in BETAS:
            continue
        period = float(r["period"]) if r["period"] and r["state"] == "OSC" else None
        table.append(dict(beta=beta, i=drive, state=r["state"], period=period,
                          switches_per_unit=2/period if period is not None else None))
    write_csv(args.out / "switch_rates.csv", table)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    intervals = []
    for ax, (beta, subset) in zip(axes, groupby(table, key=lambda row: row["beta"])):
        for state, points in groupby(subset, key=lambda row: row["state"]):
            run = list(points)
            if state == "WTA":
                ax.axvspan(run[0]["i"], run[-1]["i"], color="#dddfe2", alpha=.8)
            if state != "OSC":
                continue
            pairs = list(zip(run[:-1], run[1:]))
            for trend, group in groupby(pairs, key=lambda pair: direction(*pair)):
                sequence = list(group)
                points = [sequence[0][0], *[pair[1] for pair in sequence]]
                ax.plot([p["i"] for p in points], [p["switches_per_unit"] for p in points],
                        color=COLORS[trend], lw=2)
                first, last = points[0], points[-1]
                intervals.append(dict(beta=beta, i_start=first["i"], i_end=last["i"], trend=trend,
                                      rate_start=first["switches_per_unit"], rate_end=last["switches_per_unit"],
                                      adjacent_steps=len(sequence)))
        ax.set(xlim=(0, 2), ylim=(0, None), xlabel="Common drive I", title=f"Mutual inhibition β = {beta:g}")
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Switches per model time unit")
    legend = [Line2D([0], [0], color=COLORS[key], lw=2, label=label)
              for key, label in (("faster", "Faster"), ("slower", "Slower"), ("near_flat", "Near flat"))
              if any(row["trend"] == key for row in intervals)]
    legend.append(Patch(color="#dddfe2", label="Winner-take-all"))
    fig.legend(handles=legend, loc="outside upper center", ncols=4, frameon=False)
    fig.savefig(args.out / "levelt_iv_switch_rates.png", dpi=170)
    plt.close(fig)
    write_csv(args.out / "trend_intervals.csv", intervals)
    write_json(args.out / "settings.json", dict(source="results/m1/sweep.csv", betas=BETAS,
               rate="2 / full period", near_flat_relative_step=TREND_TOLERANCE,
               reference="Brascamp & Klink 2015, §§4.5–4.7; Platonov & Goossens 2013"))
    for value in intervals:
        print(value)


if __name__ == "__main__":
    main()
