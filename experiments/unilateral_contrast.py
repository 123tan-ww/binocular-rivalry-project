"""固定一侧输入，比较另一侧刺激减弱后两组的单次主导时长。"""

from concurrent.futures import ProcessPoolExecutor
from math import log2

from plotting.human_comparison import plot_contrast
from rivalry.io import write_csv, write_json
from .common import ROOT, options
from .m4_model_comparison import SETUPS, TARGET_PERIOD, simulate_case
from .psychophysics import BASELINE_DIR, REFERENCE_COORDINATES, human_reference, matched_baselines


CONTRASTS = (1, .5, .25, .125, .0625)
INPUT_STEPS = (.0025, .005, .01)  # 对比度每减半，输入分别降低基线的 0.25%、0.5%、1%。


def contrast_case(job):
    name, base, step, contrast = job
    fixed = float(base["i"])
    changed = fixed * (1 + step * log2(contrast))
    # 把两侧输入改写成 M4 所用的平均输入和偏置，两者相加还原固定侧。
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


def run_contrast(output, baselines, human, workers):
    rows = contrast_experiment(baselines, workers)
    write_csv(output / "data" / "unilateral_contrast.csv", rows)
    plot_contrast(rows, human, output / "figures", INPUT_STEPS[1])
    write_json(output / "contrast_settings.json", dict(
        baseline_source=(BASELINE_DIR / "matched_period_relative_bias.csv").relative_to(ROOT).as_posix(),
        contrast_reference="Cao et al. (2021), Fig. 3b left, doi:10.7554/eLife.61581",
        human_reference_coordinates=REFERENCE_COORDINATES.relative_to(ROOT).as_posix(),
        assumed_input_step_per_contrast_halving=INPUT_STEPS,
        contrast_conditions=len(rows)))
    print(f"{len(rows)} contrast conditions")


def main():
    args = options("psychophysics", parallel=True)
    human = human_reference()
    write_csv(args.out / "data" / "human_reference.csv", human)
    run_contrast(args.out, matched_baselines(), human, args.workers)


if __name__ == "__main__":
    main()
