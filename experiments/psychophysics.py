"""人体实验共用的论文估读值、周期匹配基线与轨迹校验。"""

from dataclasses import replace

from rivalry.io import read_csv, write_csv
from .common import ROOT, options, results_dir
from .m4_model_comparison import SETUPS, TARGET_PERIOD, TIGHT_SOLVER


REFERENCE_COORDINATES = ROOT / "data" / "psychophysics_reference.csv"
BASELINE_DIR = results_dir("m4") / "data"
SOURCE = results_dir("psychophysics") / "data" / "stimulus_withdrawal.csv"
RESTORE_STATE_FIELDS = ("activity_a_at_restore", "activity_b_at_restore", "slow_a_at_restore", "slow_b_at_restore")
WITHDRAWAL_FRACTIONS = (0, .33, .66, 1)
FINE_SOLVER = replace(TIGHT_SOLVER, max_step=.5, sample_step=.125)


def human_reference():
    """按原图纵轴换算秒数，分别除以各呈现条件的无扰动均值。"""
    rows = read_csv(REFERENCE_COORDINATES)
    for row in rows:
        row["level"] = float(row["level"])
        zero, top, center = (float(row[key]) for key in ("y_zero", "y_top", "marker_y"))
        row["duration_s"] = (zero - center) / (zero - top) * float(row["top_duration_s"])
    # Cao 的基线是双侧对比度都为 100%，Kang 的基线是撤去时长为零。
    baseline = {(r["study"], r["series"]): r["duration_s"] for r in rows
                if (r["study"], r["level"]) in (("Cao2021_3b", 1), ("Kang2010_3", 0))}
    for row in rows:
        row["normalized_duration"] = row["duration_s"] / baseline[row["study"], row["series"]]
    return rows


def matched_baselines():
    """只选两侧等强且已确认交替的模型，避免带入偏置实验的初态。"""
    files = ((TARGET_PERIOD, "matched_period_relative_bias.csv"),
             (None, "relative_period_sensitivity.csv"))
    baselines = {}
    for target, filename in files:
        for row in read_csv(BASELINE_DIR / filename):
            if float(row["relative_bias"]) == 0:
                key = (int(row.get("target_period", target)), row["model"])
                if row["state"] != "OSC" or abs(float(row["period"]) - key[0]) >= .01 or key in baselines:
                    raise ValueError(f"Invalid matched baseline: {key}")
                baselines[key] = row
    if baselines.keys() != {(period, name) for period in (250, 300, 350) for name in SETUPS}:
        raise ValueError("M4 output must contain both matched models at periods 250, 300, and 350")
    return baselines


def checked_trajectory(model, params, inputs, initial, duration, solver):
    trace = model.simulate(params, inputs, initial, duration, solver)
    if not trace.success or trace.state.min() < -1e-8 or trace.state.max() > 1 + 1e-8:
        raise RuntimeError(f"Invalid trajectory: {model.__name__}, inputs={inputs}")
    return trace


def main():
    """兼容原有的合并运行命令。两个实验也可各自运行。"""
    from .stimulus_withdrawal import run_withdrawal
    from .unilateral_contrast import run_contrast

    args = options("psychophysics", parallel=True)
    baselines = matched_baselines()
    human = human_reference()
    write_csv(args.out / "data" / "human_reference.csv", human)
    run_contrast(args.out, baselines, human, args.workers)
    run_withdrawal(args.out, baselines, human)


if __name__ == "__main__":
    main()
