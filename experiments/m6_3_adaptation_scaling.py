"""M6.3：缩放交接时有符号适应差相对均值的偏差，配对回放下一段。"""

from concurrent.futures import ProcessPoolExecutor
from itertools import groupby

import numpy as np

from . import m3_noise_and_adaptation as m3
from . import m6_switch_replay as replay
from .common import options
from .m6_1_adaptation_components import NEW_SEEDS, components, corr, restore
from .m6_serial_correlation import FOCUS
from rivalry.io import write_csv, write_json


COHORTS = {"m61": tuple(m3.SEEDS) + NEW_SEEDS, "new": tuple(range(9101, 9125))}
SCALES = (-1., 0., .5, 1., 1.5)
ARMS = ("reverse", "fixed", "half", "original", "amplified")
ORIGINAL = SCALES.index(1.)
BOOT_SEED, DRAWS = 630, 10000
EXAMPLES = (.5, .12, 9101, (1, 21))  # 用于讲解的两次交接，不参与选取统计样本


def interventions(a):
    """按整条轨迹的原始 D 取中心。主分析只用从未碰到界外的行。"""
    d, s = components(a)
    if not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("原始适应初值必须在 [0, 1] 内")
    centered = d - d.mean()
    requested = d.mean() + centered[:, None] * np.array(SCALES)
    requested[:, ORIGINAL] = d
    limit = np.minimum(s, 2-s)[:, None]
    outside = np.abs(requested) > limit
    # 只有保留全部交接的敏感性分析会使用边界值。先限制 D，再重建，始终保留 S。
    actual = np.clip(requested, -limit, limit)
    states = restore(actual, s[:, None])
    states[:, ORIGINAL, :] = a
    check_d, check_s = components(states)
    np.testing.assert_allclose(check_d, actual, atol=1e-14, rtol=0)
    np.testing.assert_allclose(check_s, np.broadcast_to(s[:, None], actual.shape), atol=1e-14, rtol=0)
    if not np.isfinite(states).all() or states.min() < 0 or states.max() > 1:
        raise ValueError("重建的适应量越界")
    return states, outside


def measure(x, y, outside):
    """各档在同一批交接上比较。分位点也只由原上一段计算。"""
    exact = ~outside.any(axis=1)
    result = []
    for sample, mask in (("common", exact), ("bounded", np.ones_like(exact))):
        prev, durations = x[mask], y[mask]
        bins = np.searchsorted(np.quantile(prev, [.25, .5, .75]), prev)
        if np.any(np.bincount(bins, minlength=4) == 0):
            raise ValueError("上一段时长分组为空")
        for j, scale in enumerate(SCALES):
            t = durations[:, j]
            means = [t[bins == k].mean() for k in range(4)]
            result.append(dict(sample=sample, scale=scale, pairs=len(t), adjusted=outside[mask, j].sum(),
                               r=corr(prev, t), mean_s=t.mean(), change_abs_s=np.mean(abs(t-durations[:, ORIGINAL])),
                               q1_s=means[0], q2_s=means[1], q3_s=means[2], q4_s=means[3],
                               gap_s=means[3]-means[0]))
    return result


def example_traces(u, states, future, offset, p, durations):
    """逐步复算两个示例。保存新侧减旧侧的活动差，终点补上插值交叉点。"""
    g, sigma, seed, episodes = EXAMPLES
    rows = []
    for episode in episodes:
        i = episode-1
        count = int(np.ceil(durations[i].max()/replay.DT))+2
        noise = np.array([future(j)[i] for j in range(count)])
        for j in (ORIGINAL, SCALES.index(-1.)):
            path = m3.integrate_path(p, m3.COARSE_STEP, noise, m3.DRIVE, (*u[i], *states[i, j]))
            diff = path[:, 1]-path[:, 0]
            end = np.flatnonzero(diff <= -m3.THRESHOLD)[0]
            frac = (diff[end-1]+m3.THRESHOLD)/(diff[end-1]-diff[end])
            crossing = offset[i] + (end-1+frac)*replay.DT
            np.testing.assert_allclose(crossing, durations[i, j], atol=1e-8, rtol=0)
            base = dict(g=g, sigma=sigma, seed=seed, episode=episode, scale=SCALES[j])
            rows.extend(dict(**base, time_s=offset[i]+k*replay.DT, advantage=diff[k]) for k in range(end))
            rows.append(dict(**base, time_s=crossing, advantage=-m3.THRESHOLD))
    return rows


def run_seed(job):
    cohort, g, sigma, seed = job
    side, times, u, a, future, offset, p = replay.switch_states(g, sigma, seed)
    states, outside = interventions(a)
    y = replay.integrate_branches(u, states, future, offset, p)
    np.testing.assert_allclose(y[:, ORIGINAL], times[1:], atol=1e-8, rtol=0)
    d, s = components(a)
    applied, _ = components(states)
    base = dict(cohort=cohort, g=g, sigma=sigma, seed=seed)
    stats = [dict(**base, **r) for r in measure(times[:-1], y, outside)]
    rows = []
    for i, prev in enumerate(times[:-1]):
        row = dict(**base, episode=i+1, old_side=side[i], prev_s=prev, d=d[i], s=s[i], center=d.mean(),
                   common=int(not outside[i].any()))
        for j, name in enumerate(ARMS):
            row["d_"+name] = applied[i, j]
            row["t_"+name] = y[i, j]
        rows.append(row)
    audit = dict(**base, pairs=len(d), common=(~outside.any(axis=1)).sum(), center=d.mean(),
                 min_a=states.min(), max_a=states.max(), longest_s=y.max(),
                 max_error_s=abs(y[:, ORIGINAL]-times[1:]).max())
    traces = example_traces(u, states, future, offset, p, y) if job[1:] == EXAMPLES[:3] else []
    return rows, stats, audit, traces


def interval(values, indices):
    lo, hi = np.quantile(values[indices].mean(axis=1), [.025, .975])
    return dict(mean=values.mean(), lo=lo, hi=hi)


def summarize(stats):
    summaries, contrasts = [], []
    for (cohort, g, sigma), group in groupby(stats, lambda r: (r["cohort"], r["g"], r["sigma"])):
        group = list(group)
        seeds = sorted({r["seed"] for r in group})
        n = len(seeds)
        indices = np.random.default_rng(BOOT_SEED).integers(n, size=(DRAWS, n))
        for sample in ("common", "bounded"):
            data = {(r["seed"], r["scale"]): r for r in group if r["sample"] == sample}
            rs = np.array([[data[seed, k]["r"] for k in SCALES] for seed in seeds])
            base = dict(cohort=cohort, g=g, sigma=sigma, sample=sample, seeds=n,
                        pairs=sum(data[seed, 1.]["pairs"] for seed in seeds))
            for j, k in enumerate(SCALES):
                rows = [data[seed, k] for seed in seeds]
                ci = interval(rs[:, j], indices)
                summary = dict(**base, scale=k, adjusted=sum(r["adjusted"] for r in rows),
                               r=ci["mean"], r_lo=ci["lo"], r_hi=ci["hi"],
                               negative=int((rs[:, j] < 0).sum()), positive=int((rs[:, j] > 0).sum()))
                for key in ("mean_s", "change_abs_s", "q1_s", "q2_s", "q3_s", "q4_s", "gap_s"):
                    summary[key] = np.mean([r[key] for r in rows])
                summaries.append(summary)
            adjacent = [(i-1, i) for i in range(1, len(SCALES))]
            for j, k in adjacent + [(0, ORIGINAL)]:
                delta = rs[:, k] - rs[:, j]
                contrasts.append(dict(**base, lower=SCALES[j], upper=SCALES[k],
                                      **interval(delta, indices), increased=int((delta > 0).sum())))
    return summaries, contrasts


def compute(out, workers):
    seeds = [seed for cohort in COHORTS.values() for seed in cohort]
    if len(set(seeds)) != len(seeds):
        raise ValueError("种子不得重复")
    jobs = []
    for g, sigma, detector in FOCUS:
        if detector != "confirmed":
            raise ValueError("必须采用 confirmed 判据")
        for cohort, ids in COHORTS.items():
            jobs.extend((cohort, g, sigma, seed) for seed in ids)
    events, stats, audits, traces = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rows, by_seed, audit, examples in pool.map(run_seed, jobs):
            traces.extend(examples)
            events.extend(rows)
            stats.extend(by_seed)
            audits.append(audit)
            if len(audits) % 12 == 0:
                print(f"completed {len(audits)}/{len(jobs)}", flush=True)
    summary, contrasts = summarize(stats)
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    for name, records in (("switches", events), ("by_seed", stats), ("audit", audits),
                          ("summary", summary), ("contrasts", contrasts), ("traces", traces)):
        write_csv(data / (name+".csv"), records)
    write_json(out / "settings.json", dict(
        focus=FOCUS, seeds=COHORTS, scales=dict(zip(ARMS, SCALES, strict=True)), examples=EXAMPLES,
        center="within seed and condition, all complete original switches",
        common="all five requested differences feasible at fixed S",
        bounded="all switches, project D into [-min(S,2-S), min(S,2-S)]",
        units="seconds for durations, model units for tau and step", step=m3.COARSE_STEP,
        seconds_per_unit=m3.UNIT_SECONDS, burn_seconds=m3.BURN_SECONDS, observation_seconds=replay.SECONDS,
        replay_limit_seconds=replay.HORIZON, initial=m3.INITIAL, drive=m3.DRIVE,
        threshold=m3.THRESHOLD, tau_noise=m3.TAU_NOISE, model=m3.SFA_PARAMETERS,
        statistic="equal-weight mean of within-seed Pearson correlations",
        bootstrap="paired seed percentile 95%", draws=DRAWS, bootstrap_seed=BOOT_SEED, numpy=np.__version__))


def main():
    from plotting.m6_3 import redraw_figures
    args = options("m6_3", parallel=True)
    compute(args.out, args.workers)
    redraw_figures(args.out / "data", args.out / "figures")


if __name__ == "__main__":
    main()
