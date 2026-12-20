"""M6 讲解补充。每次换手从原轨迹重新出发，只在起点替换适应，保留快活动和未来噪声。"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.special import expit

from . import m3_noise_and_adaptation as m3
from .common import results_dir
from .m6_serial_correlation import FOCUS, load_series
from rivalry.io import write_csv
from rivalry.noise import ou_noise


SECONDS = 300
HORIZON = 15  # 分支最长观察时间（秒），未完成就停止并提示
DT = m3.COARSE_STEP * m3.UNIT_SECONDS
BRANCHES = ("original", "reset_old", "reset_new", "reset_both")


def reconstruct_adaptation(activity, tau_a):
    """重建 M3 的 a[i+1] = (1-h) a[i] + h u[i]，与活动轨迹逐点对齐。"""
    h = m3.COARSE_STEP / tau_a
    initial = np.array(m3.INITIAL[2:])
    rest, _ = lfilter([h], [1., h - 1], activity[:-1], axis=0, zi=(1-h)*initial[None, :])
    return np.vstack([initial, rest])


def replay(u0, a0, future, offset, p):
    """数组第一轴为切换事件。每行第 0 列为刚卸任的一侧，第 1 列为刚接替的一侧。"""
    a = np.repeat(a0[:, None, :], len(BRANCHES), axis=1)
    # 用该种子内同一角色的均值，保留两种角色的平均差。只替换一次。
    a[:, 1, 0] = a0[:, 0].mean()
    a[:, 2, 1] = a0[:, 1].mean()
    a[:, 3, :] = a0.mean(axis=0)
    return integrate_branches(u0, a, future, offset, p)


def integrate_branches(u0, initial, future, offset, p):
    """M6 系列共用。每个事件的所有分支保留相同快活动和逐步噪声。"""
    a = initial.copy()
    u = np.repeat(u0[:, None, :], a.shape[1], axis=1)
    durations = np.full(u.shape[:2], np.nan)
    step = m3.COARSE_STEP
    for j in range(round(HORIZON / DT)):
        diff = u[:, :, 0] - u[:, :, 1]
        target = expit((m3.DRIVE - p.beta*u[:, :, ::-1] - p.g*a + future(j)[:, None, :] - p.theta) / p.k)
        a += step / p.tau_a * (u - a)
        u += step * (target - u)
        after = u[:, :, 0] - u[:, :, 1]
        i, b = np.where(np.isnan(durations) & (after >= m3.THRESHOLD))
        frac = (m3.THRESHOLD - diff[i, b]) / (after[i, b] - diff[i, b])
        durations[i, b] = offset[i] + (j + frac) * DT
        if np.isfinite(durations).all():
            return durations
    raise RuntimeError("部分分支未切换，请延长观察窗后重跑，不能直接丢弃这些分支")


def switch_states(g, sigma, seed):
    """从一条自由演化的轨迹提取相邻完整段的交接状态，并保留后续噪声。"""
    p = m3.model_params(g)
    size = round((SECONDS + m3.BURN_SECONDS) / DT) + 1
    noise = ou_noise(seed, sigma, m3.COARSE_STEP, size + round(HORIZON / DT), tau=m3.TAU_NOISE)
    activity = m3.integrate_path(p, m3.COARSE_STEP, noise[:size], m3.DRIVE, m3.INITIAL)
    adapt = reconstruct_adaptation(activity, p.tau_a)
    grid = np.arange(size) * m3.COARSE_STEP * m3.UNIT_SECONDS - m3.BURN_SECONDS
    events = m3.confirmed_switches(grid, activity, m3.THRESHOLD)
    inside = (events.t >= 0) & (events.t <= SECONDS)
    t = events.t[inside]
    sides = events.side[inside][:-1]
    # 每对时长共用的中间事件，使用阈值交叉后的第一个网格点，补回不足 1 ms 的余量。
    starts = np.searchsorted(grid, t[1:-1])
    cols = np.column_stack([sides[:-1]-1, 2-sides[:-1]])
    u0 = activity[starts[:, None], cols]
    a0 = adapt[starts[:, None], cols]

    def future(j):
        return noise[starts[:, None] + j, cols]

    return sides, np.diff(t), u0, a0, future, grid[starts] - t[1:-1], p


def run_seed(g, sigma, seed, sides, times):
    actual_sides, actual_times, u0, a0, future, offset, p = switch_states(g, sigma, seed)
    np.testing.assert_array_equal(actual_sides, sides)
    np.testing.assert_allclose(actual_times, times, atol=1e-8, rtol=0)
    durations = replay(u0, a0, future, offset, p)
    np.testing.assert_allclose(durations[:, 0], times[1:], atol=1e-8, rtol=0)
    current = times[:-1]
    groups = np.searchsorted(np.quantile(current, [.25, .5, .75]), current) + 1
    rows = [dict(g=g, sigma=sigma, seed=seed, episode=i+1, old_side=sides[i], quartile=groups[i],
                 current_s=current[i], a_old=a0[i, 0], a_new=a0[i, 1],
                 **dict(zip(BRANCHES, durations[i]))) for i in range(len(current))]
    summary = dict(g=g, sigma=sigma, seed=seed, pairs=len(current),
                   max_error_s=max(abs(durations[:, 0]-times[1:])))
    for key, values in zip(("a_old", "a_new", "a_diff", *BRANCHES),
                           (*a0.T, a0[:, 0]-a0[:, 1], *durations.T), strict=True):
        summary["r_" + key] = np.corrcoef(current, values)[0, 1]
    return rows, summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=results_dir("m6") / "replay")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    source = load_series(results_dir("m3") / "data")
    pairs, per_seed, bins = [], [], []
    for condition in FOCUS:
        g, sigma, detector = condition
        if detector != "confirmed":
            raise ValueError("本补充实验采用 M3 的确认判据")
        runs = source[condition]
        for seed, (sides, times) in sorted(runs.items()):
            rows, summary = run_seed(g, sigma, seed, sides, times)
            pairs.extend(rows)
            per_seed.append(summary)
        for q in range(1, 5):
            selected = [r for r in pairs if r["g"] == g and r["sigma"] == sigma and r["quartile"] == q]
            entry = dict(g=g, sigma=sigma, quartile=q, pairs=len(selected))
            for field in ("current_s", "a_old", "a_new", *BRANCHES):
                entry[field] = np.mean([np.mean([r[field] for r in selected if r["seed"] == s]) for s in runs])
            bins.append(entry)
    write_csv(out / "switches.csv", pairs)
    write_csv(out / "by_seed.csv", per_seed)
    write_csv(out / "quartiles.csv", bins)
    print(f"{len(pairs)} pairs, maximum unmodified replay error {max(r['max_error_s'] for r in per_seed):.3g} s")


if __name__ == "__main__":
    main()
