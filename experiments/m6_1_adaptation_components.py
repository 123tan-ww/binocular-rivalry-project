"""M6.1：分别消除交接时适应差值和总量的波动，用相同快活动和噪声回放下一段。"""

from concurrent.futures import ProcessPoolExecutor
from itertools import groupby

import numpy as np

from . import m3_noise_and_adaptation as m3
from . import m6_switch_replay as replay
from .common import options, results_dir
from .m6_serial_correlation import FOCUS, MIN_PAIRS, load_series
from rivalry.io import write_csv, write_json


NEW_SEEDS = tuple(range(7101, 7113))
ARMS = ("original", "fix_d", "fix_s", "fix_both")
PROBES = ("d_minus", "d_plus", "s_minus", "s_plus")
EPS = .01
BOOT_SEED = 612
N_BOOT = 10000


def components(a):
    """按刚结束、刚接手的顺序排列，D 保留符号。"""
    return a[..., 0] - a[..., 1], a[..., 0] + a[..., 1]


def restore(d, s):
    return np.stack(((s+d)/2, (s-d)/2), axis=-1)


def interventions(a):
    """首四列为 2×2 设计，末四列检查同样大小的局部扰动。只在起点改一次。"""
    d, s = components(a)
    dm, sm = np.full_like(d, d.mean()), np.full_like(s, s.mean())
    states = np.stack([
        a, restore(dm, s), restore(d, sm), restore(dm, sm),
        restore(d-EPS, s), restore(d+EPS, s), restore(d, s-EPS), restore(d, s+EPS),
    ], axis=1)
    if not np.isfinite(states).all() or states.min() < 0 or states.max() > 1:
        raise ValueError("重建的适应量超出 [0, 1]，不能裁剪，否则会同时改变 D 和 S")
    # 在回放之前验证重建没有改变应保留的分量。
    actual_d, actual_s = components(states[:, :4])
    np.testing.assert_allclose(actual_d, np.column_stack((d, dm, d, dm)), atol=1e-14, rtol=0)
    np.testing.assert_allclose(actual_s, np.column_stack((s, s, sm, sm)), atol=1e-14, rtol=0)
    return states


def corr(x, y):
    if len(x) < MIN_PAIRS or np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("配对不足或时长无变化，不能计算相关")
    return float(np.corrcoef(x, y)[0, 1])


def run_seed(job):
    cohort, g, sigma, seed, reference = job
    side, times, u, a, future, offset, p = replay.switch_states(g, sigma, seed)
    if reference is not None:
        ref_side, ref_times = reference
        np.testing.assert_array_equal(side, ref_side)
        np.testing.assert_allclose(times, ref_times, atol=1e-8, rtol=0)
    x = times[:-1]
    if len(x) < MIN_PAIRS:
        raise ValueError(f"{seed} 只有 {len(x)} 对完整时长")
    states = interventions(a)
    durations = replay.integrate_branches(u, states, future, offset, p)
    np.testing.assert_allclose(durations[:, 0], times[1:], atol=1e-8, rtol=0)
    d, s = components(a)
    base = dict(cohort=cohort, g=g, sigma=sigma, seed=seed)
    summary = dict(**base, pairs=len(x), min_a=states.min(), max_a=states.max(),
                   max_error_s=np.max(abs(durations[:, 0]-times[1:])),
                   mean_d=d.mean(), mean_s=s.mean(), sd_d=d.std(ddof=1), sd_s=s.std(ddof=1),
                   r_prev_d=corr(x, d), r_prev_s=corr(x, s))
    for j, arm in enumerate(ARMS):
        y = durations[:, j]
        summary[f"r_{arm}"] = corr(x, y)
        summary[f"mean_{arm}_s"] = y.mean()
        summary[f"mae_{arm}_s"] = np.mean(abs(y-durations[:, 0]))
    # 直接比较两个单独干预对相关的影响。同一种子先配对，再跨种子求平均。
    summary["drop_d"] = summary["r_original"] - summary["r_fix_d"]
    summary["drop_s"] = summary["r_original"] - summary["r_fix_s"]
    summary["extra_drop_d"] = summary["drop_d"] - summary["drop_s"]
    for key, j in (("d", 4), ("s", 6)):
        diff = durations[:, j+1] - durations[:, j]
        summary[f"probe_{key}_s"] = diff.mean()
        summary[f"probe_abs_{key}_s"] = np.mean(abs(diff))
    summary["probe_abs_gap_s"] = summary["probe_abs_d_s"] - summary["probe_abs_s_s"]

    q = 1 + np.searchsorted(np.quantile(x, [.25, .5, .75]), x)
    rows = [dict(**base, episode=i+1, old_side=side[i], quartile=q[i], prev_s=x[i],
                 a_old=a[i, 0], a_new=a[i, 1], d=d[i], s=s[i],
                 **dict(zip(ARMS + PROBES, values, strict=True))) for i, values in enumerate(durations)]
    bins = []
    for k in range(1, 5):
        mask = q == k
        bins.append(dict(**base, quartile=k, pairs=int(mask.sum()), prev_s=x[mask].mean(),
                         **dict(zip(ARMS, durations[mask, :4].mean(axis=0), strict=True))))
    return rows, summary, bins


def summarize(per_seed):
    """每一行是一个种子；按整行配对重采样，配对差使用相同重采样下标。"""
    result = []
    for (cohort, g, sigma), runs in groupby(per_seed, lambda r: (r["cohort"], r["g"], r["sigma"])):
        runs = list(runs)
        n = len(runs)
        row = dict(cohort=cohort, g=g, sigma=sigma, seeds=n, pairs=sum(r["pairs"] for r in runs),
                   min_a=min(r["min_a"] for r in runs), max_a=max(r["max_a"] for r in runs),
                   max_error_s=max(r["max_error_s"] for r in runs))
        indices = np.random.default_rng(BOOT_SEED).integers(0, n, size=(N_BOOT, n))
        for name in runs[0]:
            if name in row or name == "seed":
                continue
            values = np.array([r[name] for r in runs])
            row[name] = values.mean()
            if name in ("drop_d", "drop_s", "extra_drop_d", "probe_abs_gap_s"):
                lo, hi = np.quantile(values[indices].mean(axis=1), [.025, .975])
                row[name+"_lo"], row[name+"_hi"] = lo, hi
                row[name+"_positive"] = int(np.count_nonzero(values > 0))
        result.append(row)
    return result


def compute(out, workers):
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    source = load_series(results_dir("m3") / "data")
    jobs = []
    for condition in FOCUS:
        g, sigma, detector = condition
        if detector != "confirmed":
            raise ValueError("M6.1 采用 confirmed 判据")
        for seed, reference in sorted(source[condition].items()):
            if seed in NEW_SEEDS:
                raise ValueError("独立复核种子与原始种子重叠")
            jobs.append(("m3", g, sigma, seed, reference))
        jobs.extend(("new", g, sigma, seed, None) for seed in NEW_SEEDS)
    rows, per_seed, bins = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for pairs, seed, quartiles in pool.map(run_seed, jobs):
            rows.extend(pairs)
            per_seed.append(seed)
            bins.extend(quartiles)
            print(f"g={seed['g']} seed={seed['seed']} pairs={len(pairs)}", flush=True)
    summary = summarize(per_seed)
    write_csv(data / "switches.csv", rows)
    write_csv(data / "by_seed.csv", per_seed)
    write_csv(data / "quartiles.csv", bins)
    write_csv(data / "summary.csv", summary)
    write_json(out / "settings.json", dict(
        focus=FOCUS, m3_seeds=[sorted(source[c]) for c in FOCUS], new_seeds=NEW_SEEDS,
        arms=ARMS, probes=PROBES, epsilon=EPS, reference="within seed and condition, at switch",
        units="seconds for durations, model units for tau and step", step=m3.COARSE_STEP,
        seconds_per_unit=m3.UNIT_SECONDS, burn_seconds=m3.BURN_SECONDS, observation_seconds=replay.SECONDS,
        replay_limit_seconds=replay.HORIZON, initial=m3.INITIAL, drive=m3.DRIVE,
        threshold=m3.THRESHOLD, tau_noise=m3.TAU_NOISE, model=m3.SFA_PARAMETERS,
        statistic="equal-weight mean of within-seed Pearson correlations",
        bootstrap="paired seed percentile 95%", bootstrap_seed=BOOT_SEED,
        draws=N_BOOT, numpy=np.__version__))
    for row in summary:
        print(row["cohort"], row["g"], [round(row[f"r_{k}"], 4) for k in ARMS])


def main():
    from plotting.m6_1 import redraw_figures
    args = options("m6_1", parallel=True)
    compute(args.out, args.workers)
    redraw_figures(args.out / "data", args.out / "figures")


if __name__ == "__main__":
    main()
