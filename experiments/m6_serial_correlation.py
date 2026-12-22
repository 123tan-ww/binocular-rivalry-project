"""M6：用 M3 的完整主导段分析序列相关，再用独立种子改变慢反馈和噪声的时间尺度。"""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import groupby

import numpy as np

from plotting.m6 import redraw_figures
from rivalry.io import read_csv, write_csv, write_json
from rivalry.noise import ou_noise
from . import m3_noise_and_adaptation as m3
from .common import options, results_dir


LAGS = range(1, 11)
MIN_PAIRS = 10
PERMUTATIONS = 2000
SHUFFLE_SEED = 42
FOCUS = ((.30, .12, "confirmed"), (.50, .12, "confirmed"))
CONTROL_SEEDS = range(6101, 6107)
CONTROL_SECONDS = 300
CONTROL_G, CONTROL_SIGMA = .5, .12


def load_series(source):
    """以逐种子表为准保留零段轨迹，按 episode 排序，拒绝缺段或跨侧顺序错误。"""
    def key(row):
        return float(row["g"]), float(row["sigma"]), row["detector"], int(row["seed"])

    rows = defaultdict(list)
    for r in read_csv(source / "dominance_episodes.csv"):
        rows[key(r)].append((int(r["episode"]), int(r["side"]), float(r["duration_seconds"])))

    groups = defaultdict(dict)
    for r in read_csv(source / "per_seed.csv"):
        g, sigma, detector, seed = k = key(r)
        episodes = sorted(rows.pop(k, []))
        group = groups[g, sigma, detector]
        if seed in group or len(episodes) != int(r["n"]):
            raise ValueError(f"per_seed.csv 重复或段数不符 {k}")
        sides = np.array([side for _, side, _ in episodes], dtype=int)
        times = np.array([t for _, _, t in episodes])
        if (any(i != j for j, (i, _, _) in enumerate(episodes, 1))
                or not np.isin(sides, [1, 2]).all() or (np.diff(sides) == 0).any()
                or not np.isfinite(times).all() or (times <= 0).any()):
            raise ValueError(f"主导段编号、侧别或时长异常 {k}")
        group[seed] = (sides, times)
    if rows:
        raise ValueError("有主导段缺少对应的 per_seed.csv 记录")
    return groups


def lag_r(times, lag):
    """最后一维是段序号。每行分别对齐两列、减去各自均值，再计算 Pearson r。"""
    if lag < 1:
        raise ValueError("lag 必须为正数")
    if times.shape[-1] - lag < MIN_PAIRS:
        return np.full(times.shape[:-1], np.nan)
    left, right = times[..., :-lag], times[..., lag:]
    x = left - left.mean(axis=-1, keepdims=True)
    y = right - right.mean(axis=-1, keepdims=True)
    scale = np.sqrt((x*x).sum(axis=-1) * (y*y).sum(axis=-1))
    valid = (scale > 0) & (np.ptp(left, axis=-1) > 0) & (np.ptp(right, axis=-1) > 0)
    return np.divide((x*y).sum(axis=-1), scale, out=np.full_like(scale, np.nan), where=valid)


def shuffle_sides(sides, times, rng, repeats):
    """第 0 行保留原序列。每次仅交换同一侧的时长，保持主导方顺序和各侧分布。"""
    samples = np.tile(times, (repeats + 1, 1))
    for side in (1, 2):
        mask = sides == side
        samples[1:, mask] = rng.permuted(samples[1:, mask], axis=1)
    return samples


def analyze_group(condition, runs, rng, repeats):
    g, sigma, detector = condition
    base = dict(g=g, sigma=sigma, detector=detector)
    details, summaries = [], []
    values = defaultdict(list)
    for seed, (sides, times) in sorted(runs.items()):
        samples = shuffle_sides(sides, times, rng, repeats) if len(times) > MIN_PAIRS else times[None, :]
        for lag in LAGS:
            pairs = max(0, len(times) - lag)
            r = lag_r(samples, lag)
            status = "ok" if np.isfinite(r[0]) else ("too_short" if pairs < MIN_PAIRS else "constant")
            details.append(dict(**base, seed=seed, lag=lag, episodes=len(times), pairs=pairs,
                                r=r[0] if status == "ok" else None, status=status))
            if status == "ok":
                values[lag].append(r)

    for lag in LAGS:
        selected = values[lag]
        row = dict(**base, lag=lag, seeds_total=len(runs), seeds_used=len(selected),
                   pairs=sum(d["pairs"] for d in details if d["lag"] == lag and d["status"] == "ok"))
        if selected:
            # 各种子等权。同一轮置换中如有种子无法计算，整轮排除以保持权重一致。
            means = np.mean(selected, axis=0)
            observed, null = means[0], means[1:]
            null = null[np.isfinite(null)]
            row.update(mean_r=observed, null_n=len(null))
            if len(null):
                lo, hi = np.quantile(null, [.025, .975])
                tail = min(np.count_nonzero(null <= observed), np.count_nonzero(null >= observed))
                row.update(null_low=lo, null_high=hi, p_two_sided=min(1., 2 * (1 + tail) / (1 + len(null))))
        summaries.append(row)
    # 在一个条件、一个判据内校正各滞后量的检验，保留原始 p 便于复核。
    tested = sorted((r for r in summaries if "p_two_sided" in r), key=lambda r: r["p_two_sided"])
    adjusted = 0.
    for i, row in enumerate(tested):
        adjusted = max(adjusted, min(1., (len(tested) - i) * row["p_two_sided"]))
        row["p_holm"] = adjusted
    return details, summaries


def analyze(groups, repeats=PERMUTATIONS):
    rng = np.random.default_rng(SHUFFLE_SEED)
    details, summaries, adjacent = [], [], []
    if not set(FOCUS).issubset(groups):
        raise ValueError("M3 缺少主分析条件，请检查 FOCUS 和上游结果")
    # 固定原先探索的两组及其顺序，后续添加条件不影响其置换结果。
    for key in [*FOCUS, *sorted(groups.keys() - set(FOCUS))]:
        runs = groups[key]
        d, s = analyze_group(key, runs, rng, repeats)
        details.extend(d)
        summaries.extend(s)
        if key in FOCUS:
            for seed, (sides, times) in sorted(runs.items()):
                for i in range(len(times) - 1):
                    adjacent.append(dict(g=key[0], sigma=key[1], detector=key[2], seed=seed,
                                         episode=i+1, side=sides[i], current_s=times[i], next_s=times[i+1]))
    return details, summaries, adjacent


def control_job(job):
    """相同种子在五个条件下共用高斯随机数，改变 OU 相关时间时重新生成噪声路径。"""
    tau_a, tau_n, seed = job
    step = m3.COARSE_STEP
    count = int(round((CONTROL_SECONDS + m3.BURN_SECONDS) / (step * m3.UNIT_SECONDS))) + 1
    noise = ou_noise(seed, CONTROL_SIGMA, step, count, tau=tau_n)
    params = replace(m3.model_params(CONTROL_G), tau_a=tau_a)
    activity = m3.integrate_path(params, step, noise, m3.DRIVE, m3.INITIAL)
    _, stats = m3.analyze(activity, step, CONTROL_SECONDS)
    times = stats["confirmed"]["durations"]
    info = dict(tau_a=tau_a, tau_n=tau_n, seed=seed)
    row = dict(**info, episodes=len(times), mean_seconds=stats["confirmed"]["mean"])
    for lag in (1, 2):
        r = float(lag_r(times, lag))
        row[f"r{lag}"] = r if np.isfinite(r) else None
    return row, [dict(**info, episode=i, duration_seconds=t) for i, t in enumerate(times, 1)]


def controls(workers, data):
    a, n = m3.SFA_PARAMETERS["tau_a"], m3.TAU_NOISE
    settings = [(a, n), (a/2, n), (a*2, n), (a, n/2), (a, n*2)]
    jobs = [(ta, tn, seed) for ta, tn in settings for seed in CONTROL_SEEDS]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        runs, episodes = zip(*executor.map(control_job, jobs))
    write_csv(data / "control_episodes.csv", [r for group in episodes for r in group])
    write_csv(data / "control_seeds.csv", runs)
    summary = []
    for (ta, tn), group in groupby(runs, lambda r: (r["tau_a"], r["tau_n"])):
        rows = list(group)
        row = dict(tau_a=ta, tau_n=tn, episodes=sum(r["episodes"] for r in rows))
        for key in ("r1", "r2"):
            values = [r[key] for r in rows if r[key] is not None]
            row[f"n_{key}"] = len(values)
            row[f"mean_{key}"] = np.mean(values) if values else None
        summary.append(row)
    write_csv(data / "control_summary.csv", summary)


def main():
    args = options("m6", parallel=True)
    data = args.out / "data"
    source = results_dir("m3") / "data"
    details, summaries, adjacent = analyze(load_series(source))
    write_csv(data / "per_seed.csv", details)
    write_csv(data / "lag_summary.csv", summaries)
    write_csv(data / "adjacent_pairs.csv", adjacent)
    controls(args.workers, data)
    write_json(args.out / "settings.json", dict(
        source=source.parent.name, files=["dominance_episodes.csv", "per_seed.csv"],
        focus=FOCUS, lags=list(LAGS), minimum_pairs=MIN_PAIRS, numpy=np.__version__,
        statistic="equal-weight mean of within-seed lagged Pearson r",
        permutation="shuffle within seed and side, equal-tail test, Holm across lags per condition/detector",
        permutations=PERMUTATIONS, seed=SHUFFLE_SEED,
        control=dict(g=CONTROL_G, sigma=CONTROL_SIGMA, seeds=list(CONTROL_SEEDS),
                     seconds=CONTROL_SECONDS, burn_seconds=m3.BURN_SECONDS, detector="confirmed",
                     threshold=m3.THRESHOLD, step=m3.COARSE_STEP, seconds_per_unit=m3.UNIT_SECONDS,
                     drive=m3.DRIVE, initial=m3.INITIAL, baseline_tau_n=m3.TAU_NOISE,
                     baseline_params=m3.SFA_PARAMETERS)))
    redraw_figures(data, args.out / "figures")
    for row in summaries:
        if row["lag"] == 1 and row["detector"] == "confirmed":
            value = f"{row['mean_r']:.4f}" if row["seeds_used"] else "NA"
            print(f"g={row['g']}, sigma={row['sigma']}, seeds={row['seeds_used']}, r1={value}")


if __name__ == "__main__":
    main()
