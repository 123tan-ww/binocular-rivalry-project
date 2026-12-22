"""M6.4：每次交接都改写适应差值，直接测量连续生成的主导序列。"""
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby

import numpy as np

from rivalry.io import read_csv, write_csv, write_json
from rivalry.noise import ou_noise
from . import m3_noise_and_adaptation as m3
from .common import options, results_dir
from .m6_3_adaptation_scaling import COHORTS, FOCUS, SCALES, interval
from .m6_serial_correlation import lag_r

BLOCK = 300
DT = m3.COARSE_STEP * m3.UNIT_SECONDS
DRAWS, RNG = 10000, 640


def reference_centers():
    rows = read_csv(results_dir("m6_3") / "data/audit.csv")
    centers = {}
    for g, sigma, _ in FOCUS:
        ref = [r for r in rows if r["cohort"] == "m61" and float(r["g"]) == g
               and float(r["sigma"]) == sigma]
        if sorted(int(r["seed"]) for r in ref) != sorted(COHORTS["m61"]):
            raise ValueError("缺少校准种子或种子重复")
        centers[g] = float(np.mean([float(r["center"]) for r in ref]))
    return centers


def update(a, b, sign, scale, center):
    """sign=1 表示 A 接手，旧侧 B；sign=-1 表示 B 接手，旧侧 A。"""
    s, d = a+b, sign*(b-a)
    if scale == 1:
        return a, b, d, d, False
    target = center + scale*(d-center)
    bound = min(s, 2-s)
    used = max(-bound, min(bound, target))
    return (s-sign*used)/2, (s+sign*used)/2, d, used, used != target


def simulate(g, noise, scale, center):
    # 与 M3 同步欧拉一致。始终按物理 A、B 两列读噪声，交接时只重排适应。
    p = m3.model_params(g)
    step, slow = m3.COARSE_STEP, m3.COARSE_STEP/p.tau_a
    beta, theta, gain = p.beta, p.theta, 1/p.k
    drive, threshold, logistic = m3.DRIVE, m3.THRESHOLD, m3.logistic
    u, v, a, b = m3.INITIAL
    side = 1 if u-v >= threshold else -1 if v-u >= threshold else 0
    events = []
    n = memoryview(noise)
    for i in range(len(noise)-1):
        prev = u-v
        f1 = logistic(gain*(drive-beta*v-g*a+n[i, 0]-theta))
        f2 = logistic(gain*(drive-beta*u-g*b+n[i, 1]-theta))
        a += slow*(u-a)
        b += slow*(v-b)
        u += step*(f1-u)
        v += step*(f2-v)
        diff = u-v
        sign = 1 if diff >= threshold else -1 if diff <= -threshold else 0
        if not sign or sign == side:
            continue
        last, side = side, sign
        if not last:
            continue
        t = (i+(side*threshold-prev)/(diff-prev))*DT-m3.BURN_SECONDS
        if t < 0:
            continue
        # 预运行结束后第一次完整交接起实施反馈，不使用该轨迹未来信息。
        a, b, d, used, clipped = update(a, b, sign, scale, center)
        events.append((t, sign, d, used, a+b, int(clipped)))
    return events


def metrics(episodes):
    t, side, raw, used, total, clip, durations = np.array(episodes).T
    if len(t) < 20 or np.any(durations <= 0) or np.any(np.diff(side) == 0):
        raise ValueError("主导段不足或事件异常")
    result = dict(n=len(t), mean_s=durations.mean(), cv=m3.cv(durations),
                  clipped=int(clip.sum()), clip_rate=clip.mean(), short_rate=np.mean(durations < .1),
                  a_share=durations[side == 1].sum()/durations.sum(),
                  mean_in=raw.mean(), mean_out=used.mean(), mean_total=total.mean())
    for k in range(1, 6):
        result[f"r{k}"] = float(lag_r(durations, k))
    return result


def run(job):
    g, sigma, seed, scale, center, blocks = job
    size = 1 + round((BLOCK*blocks+m3.BURN_SECONDS)/DT)
    noise = ou_noise(seed, sigma, m3.COARSE_STEP, size, tau=m3.TAU_NOISE)
    events = simulate(g, noise, scale, center)
    complete = [(*a, b[0]-a[0]) for a, b in zip(events, events[1:])]
    base = dict(g=g, sigma=sigma, scale=scale, seed=seed)
    scores = [dict(**base, block=0, **metrics(complete))]
    if blocks > 1:
        for j in range(blocks):
            inside = [r for r in complete if r[0] >= j*BLOCK and r[0]+r[-1] <= (j+1)*BLOCK]
            scores.append(dict(**base, block=j+1, **metrics(inside)))
    rows = [dict(**base, episode=i, start_s=t, side=1 if side == 1 else 2, raw_d=d, used_d=used,
                 total=total, clipped=clip, duration_s=duration)
            for i, (t, side, d, used, total, clip, duration) in enumerate(complete, 1)]
    return rows, scores


def aggregate(scores):
    def key(r):
        return r["g"], r["block"], r["scale"]
    summary = []
    by_id = {(r["g"], r["scale"], r["seed"], r["block"]): r for r in scores}
    for (g, block, scale), group in groupby(sorted(scores, key=key), key):
        group = list(group)
        n = len(group)
        ix = np.random.default_rng(RNG).integers(n, size=(DRAWS, n))
        baseline = [by_id[g, 1., r["seed"], block]["r1"] for r in group]
        x = np.array([r["r1"] for r in group])
        bounds, delta = interval(x, ix), interval(x-baseline, ix)
        item = dict(g=g, block=block, scale=scale, seeds=n, segments=sum(r["n"] for r in group),
                    negative=int((x < 0).sum()), positive=int((x > 0).sum()),
                    lo=bounds["lo"], hi=bounds["hi"], change=delta["mean"],
                    change_lo=delta["lo"], change_hi=delta["hi"])
        for name in ("r1", "r2", "r3", "r4", "r5", "mean_s", "cv", "clip_rate", "short_rate",
                     "a_share", "mean_in", "mean_out"):
            item[name] = np.mean([r[name] for r in group])
        if block > 1:
            drift = interval(x-[by_id[g, scale, r["seed"], 1]["r1"] for r in group], ix)
        else:
            drift = dict(mean=None, lo=None, hi=None)
        summary.append(dict(**item, vs_first=drift["mean"], drift_lo=drift["lo"], drift_hi=drift["hi"]))
    return summary


def compute(out, workers, seeds=COHORTS["new"], blocks=1):
    if set(seeds) & set(COHORTS["m61"]) or len(seeds) != len(set(seeds)):
        raise ValueError("种子必须独立于校准组且无重复")
    centers = reference_centers()
    jobs = [(g, sigma, seed, scale, centers[g], blocks) for g, sigma, _ in FOCUS
            for scale in SCALES for seed in seeds]
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    stats = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def episodes():
            for j, (rows, scores) in enumerate(pool.map(run, jobs), 1):
                stats.extend(scores)
                yield from rows
                if j % len(seeds) == 0:
                    print(f"completed {j}/{len(jobs)}", flush=True)
        write_csv(data/"episodes.csv", list(episodes()))
    write_csv(data/"by_seed.csv", stats)
    write_csv(data/"summary.csv", aggregate(stats))
    write_json(out/"settings.json", dict(
        seeds=seeds, focus=FOCUS, scales=SCALES, centers=centers, calibration=COHORTS["m61"],
        center_source="M6.3 m61, equal weight per trajectory", block_seconds=BLOCK, blocks=blocks,
        boundary="project D at fixed S; start at first confirmed switch in observation window",
        step=m3.COARSE_STEP, seconds_per_unit=m3.UNIT_SECONDS, burn_seconds=m3.BURN_SECONDS,
        tau_noise=m3.TAU_NOISE, threshold=m3.THRESHOLD, initial=m3.INITIAL, model=m3.SFA_PARAMETERS,
        drive=m3.DRIVE, bootstrap_seed=RNG, draws=DRAWS, numpy=np.__version__))


def main():
    from plotting.m6_continuous import redraw_closed
    args = options("m6_4", parallel=True)
    compute(args.out, args.workers)
    redraw_closed(args.out/"data", args.out/"figures")


if __name__ == "__main__":
    main()
