"""M7：只用无撤去基线标定 OU 强度，再对同一起点实施四档刺激撤去。"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import groupby
from math import exp

import numpy as np

from .common import options
from .m4_model_comparison import SETUPS, TARGET_PERIOD
from .psychophysics import WITHDRAWAL_FRACTIONS, SOURCE, human_reference, matched_baselines
from rivalry.io import read_csv, write_csv, write_json
from rivalry.noise import ou_noise


CAL = tuple(range(20001, 20321))
TEST = tuple(range(30001, 30501))
GRID = (.0025, .005, .0075, .01, .015, .02, .025, .03, .04, .05, .06, .08, .10, .12)
BASE_CV = .5
STEP, FINE, UNIT = .1, .05, .01
BURN, FIND, WINDOW, TAU = 1200, 3000, 1500, 10
PROTOCOLS = {"main": (STEP, 0.), "fine": (FINE, 0.), "confirmed": (STEP, .02)}
DRAWS = 5000
RNG = 700


def evolve(state, model, drive, noise, start, steps, h, threshold, pause=0, find_onset=False):
    """欧拉同步更新。寻找预运行后的第二次 A 起点，或 B 首次反超。返回已走步数和插值时间。"""
    _, p, _, _ = SETUPS[model]
    adaptation = model == "Adaptation-LC"
    beta, theta, k = p.beta, p.theta, p.k
    gain = p.g if adaptation else p.gamma
    slow = h / (p.tau_a if adaptation else p.tau_d)
    u, v, a, b = state
    side = 1 if u >= v else -1
    starts = 0
    burn = round(BURN/h)
    for j in range(steps):
        prev = u-v
        ia = drive + noise[start+j, 0] - theta
        ib = (0. if j < pause else drive) + noise[start+j, 1] - theta
        if adaptation:
            f = 1/(1+exp((beta*v+gain*a-ia)/k))
            q = 1/(1+exp((beta*u+gain*b-ib)/k))
            a += slow*(u-a)
            b += slow*(v-b)
        else:
            f = 1/(1+exp((beta*v*b-ia)/k))
            q = 1/(1+exp((beta*u*a-ib)/k))
            a += slow*(1-a-gain*u*a)
            b += slow*(1-b-gain*v*b)
        u += h*(f-u)
        v += h*(q-v)
        diff = u-v
        if find_onset:
            if side == 1 and diff < -threshold:
                side = -1
            elif side == -1 and diff > threshold:
                side = 1
                if j >= burn:
                    starts += 1
                    if starts == 2:
                        return (u, v, a, b), j+1, (j+1)*h
        elif diff < -threshold:
            fraction = (prev+threshold)/(prev-diff)
            return (u, v, a, b), j+1, (j+fraction)*h
    return (u, v, a, b), steps, None


def trial(job):
    model, drive, seed, sigma, protocol, baseline = job
    h, threshold = PROTOCOLS[protocol]
    pauses = [0] if baseline is None else [round(f*baseline/h) for f in WITHDRAWAL_FRACTIONS]
    find = round((BURN+FIND)/h)
    window = round(WINDOW/h)
    stride = round(h/FINE)
    # 细、粗步长共享 OU 路径。每个分支用同一绝对时刻的噪声，撤去仅关闭 B 的恒定驱动。
    count = (find+max(pauses)+window)*stride+1
    raw = ou_noise(seed, sigma, FINE, count, tau=TAU) if sigma else np.zeros((count, 2))
    noise = memoryview(raw[::stride])
    state, index, t = evolve(SETUPS[model][2], model, drive, noise, 0, find, h, threshold, find_onset=True)
    rows = []
    for fraction, gap in zip(WITHDRAWAL_FRACTIONS, pauses):
        latency = None
        status = "no_onset"
        if t is not None:
            _, steps, loss = evolve(state, model, drive, noise, index, gap+window, h, threshold, gap)
            if loss is None:
                status = "no_switch_in_window"
            elif steps <= gap:
                status = "lost_during_withdrawal"
            else:
                status, latency = "switch_observed", (loss-gap*h)*UNIT
        rows.append(dict(model=model, protocol=protocol, seed=seed, sigma=sigma, drive=drive,
                         fraction=fraction, gap_s=gap*h*UNIT, status=status, remaining_s=latency,
                         start_s=None if t is None else t*UNIT, u_a=state[0], u_b=state[1],
                         slow_a=state[2], slow_b=state[3]))
    return rows


def statistics(rows):
    times = np.array([r["remaining_s"] for r in rows if r["status"] == "switch_observed"])
    counts = {s: sum(r["status"] == s for r in rows) for s in
              ("no_onset", "lost_during_withdrawal", "no_switch_in_window", "switch_observed")}
    if sum(counts.values()) != len(rows) or len(times) < 2 or np.min(times) <= 0:
        raise ValueError("状态或剩余时间异常")
    return dict(trials=len(rows), **counts, mean_s=times.mean(), sd_s=times.std(ddof=1),
                cv=times.std(ddof=1)/times.mean(), median_s=np.median(times))


def select(candidates):
    eligible = [r for r in candidates if r["switch_observed"] == r["trials"]]
    if not eligible:
        raise ValueError("无完整标定条件")
    return min(eligible, key=lambda r: (r["cv_error"], r["sigma"]))


def simulate(pool, model, drive, seeds, sigma, protocol="main", baseline=None):
    jobs = [(model, drive, seed, sigma, protocol, baseline) for seed in seeds]
    return [row for batch in pool.map(trial, jobs, chunksize=8) for row in batch]


def calibrate(pool, drives):
    candidates, records = [], []
    for model, drive in drives.items():
        for sigma in GRID:
            rows = simulate(pool, model, drive, CAL, sigma)
            stats = statistics(rows)
            candidates.append(dict(model=model, protocol="main", sigma=sigma, **stats,
                                   cv_error=abs(stats["cv"]-BASE_CV)))
            records.extend(rows)
            print(f"{model} sigma={sigma} CV={stats['cv']:.3f} mean={stats['mean_s']:.3f}", flush=True)
        best = select([r for r in candidates if r["model"] == model])
        for r in candidates:
            if r["model"] == model:
                r["selected"] = int(r is best)
        # 两个敏感性对照沿用所选强度，只在无撤去校准组重新量基线。
        for protocol in ("fine", "confirmed"):
            rows = simulate(pool, model, drive, CAL, best["sigma"], protocol)
            stats = statistics(rows)
            candidates.append(dict(model=model, protocol=protocol, sigma=best["sigma"], **stats,
                                   cv_error=abs(stats["cv"]-BASE_CV), selected=1))
            records.extend(rows)
    return candidates, records


def comparisons(rows):
    """按同一试次的四档结果配对重采样，分别计算恢复后条件均值、CV 与归一化区间。"""
    human = {r["level"]: r["normalized_duration"] for r in human_reference()
             if r["study"] == "Kang2010_3" and r["series"] == "counterphase"}
    clean = {(r["model"], float(r["withdrawal_fraction"])): float(r["remaining_normalized"])
             for r in read_csv(SOURCE) if int(r["target_period"]) == TARGET_PERIOD
             and float(r["onset_fraction"]) == 0}
    result = []
    for (model, protocol), batch in groupby(rows, lambda r: (r["model"], r["protocol"])):
        batch = list(batch)
        branches = [[r for r in batch if r["fraction"] == f] for f in WITHDRAWAL_FRACTIONS]
        if any(tuple(r["seed"] for r in arm) != TEST for arm in branches):
            raise ValueError("测试分支未按种子配对")
        ix = np.random.default_rng(RNG).integers(len(TEST), size=(DRAWS, len(TEST)))
        baseline = statistics(branches[0])["mean_s"]
        for arm in branches:
            r = arm[0]
            f = r["fraction"]
            stats = statistics(arm)
            t = np.array([a["remaining_s"] for a in arm], dtype=float)
            sample = t[ix]
            boot_mean = np.nanmean(sample, axis=1)
            if f == 0:
                boot_base = boot_mean
            lo, hi = np.quantile(boot_mean/boot_base, [.025, .975])
            cv_lo, cv_hi = np.quantile(np.nanstd(sample, axis=1, ddof=1)/boot_mean, [.025, .975])
            ratio = stats["mean_s"]/baseline
            ref, silent = human[f], clean[model, f]
            result.append(dict(model=model, protocol=protocol, sigma=r["sigma"], fraction=f,
                               gap_s=r["gap_s"], **stats, baseline_s=baseline, normalized=ratio,
                               lo=lo, hi=hi, cv_lo=cv_lo, cv_hi=cv_hi, human=ref, deterministic=silent,
                               gain_pp=100*(abs(silent-ref)-abs(ratio-ref))))
    return result


def duration_control(pool, drives, calibration, tests):
    """在相同秒数下比对有无噪声，分开检查噪声与重测基线引起的撤去时长变化。"""
    controlled, summaries = [], []
    for model, drive in drives.items():
        cal = next(r for r in calibration if r["model"] == model and r["protocol"] == "main"
                   and r["selected"])
        original = [r for r in tests if r["model"] == model and r["protocol"] == "main"]
        longer = simulate(pool, model, drive, TEST, cal["sigma"], "main", TARGET_PERIOD/2)
        for a, b in zip(original, longer, strict=True):
            if any(a[k] != b[k] for k in ("seed", "fraction", "start_s", "slow_a", "slow_b", "u_a", "u_b")):
                raise ValueError("等时对照的交接状态未配对")
            if a["fraction"] == 0 and a["remaining_s"] != b["remaining_s"]:
                raise ValueError("等时对照零撤去失配")
        controlled.extend(longer)
        for condition, duration, noisy in (("original", TARGET_PERIOD/2, longer),
                                           ("remeasured", cal["mean_s"]/UNIT, original)):
            silent = trial((model, drive, 0, 0., "main", duration))
            baseline = statistics([r for r in noisy if r["fraction"] == 0])["mean_s"]
            for clean in silent:
                f = clean["fraction"]
                branch = [r for r in noisy if r["fraction"] == f]
                stats = statistics(branch)
                if clean["status"] != "switch_observed" or clean["gap_s"] != branch[0]["gap_s"]:
                    raise ValueError("等时对照状态异常")
                summaries.append(dict(model=model, schedule=condition, fraction=f, gap_s=clean["gap_s"],
                                      silent_s=clean["remaining_s"], silent_ratio=clean["remaining_s"]/silent[0]["remaining_s"],
                                      noisy_ratio=stats["mean_s"]/baseline, **stats))
    return controlled, summaries


def compute(out, workers):
    if set(CAL) & set(TEST):
        raise ValueError("校准种子与评估种子必须分开")
    data = out/"data"
    data.mkdir(parents=True, exist_ok=True)
    base = matched_baselines()
    drives = {name: float(base[TARGET_PERIOD, name]["i"]) for name in SETUPS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        calibration, records = calibrate(pool, drives)
        write_csv(data/"calibration.csv", calibration)
        write_csv(data/"calibration_trials.csv", records)
        rows = []
        for r in calibration:
            if r["selected"]:
                print("test", r["model"], r["protocol"], r["sigma"], flush=True)
                rows.extend(simulate(pool, r["model"], drives[r["model"]], TEST, r["sigma"],
                                     r["protocol"], r["mean_s"]/UNIT))
        controlled, summaries = duration_control(pool, drives, calibration, rows)
    write_csv(data/"fixed_gap_trials.csv", controlled)
    write_csv(data/"duration_control.csv", summaries)
    write_csv(data/"trials.csv", rows)
    write_csv(data/"summary.csv", comparisons(rows))
    checks = []
    for name, drive in drives.items():
        checks.extend(trial((name, drive, 0, 0., "fine", TARGET_PERIOD/2)))
    write_csv(data/"zero_noise.csv", checks)
    write_json(out/"settings.json", dict(
        models={k: asdict(v[1]) for k, v in SETUPS.items()}, drives=drives, target_period=TARGET_PERIOD,
        protocols=PROTOCOLS, calibration_seeds=[CAL[0], CAL[-1]], test_seeds=[TEST[0], TEST[-1]],
        sigma_grid=GRID, target_cv=BASE_CV, fractions=WITHDRAWAL_FRACTIONS, tau_noise=TAU,
        seconds_per_unit=UNIT, burn=BURN, onset_window=FIND, after_restore_window=WINDOW,
        noise="continuous on both sides, B constant input set to zero during withdrawal",
        duration_control="same seeds, also hold physical gaps at fractions of 1.5 seconds",
        onset="second A crossing after burn, at grid point", draws=DRAWS, bootstrap_seed=RNG,
        reference="Kang & Blake 2010, Fig. 3C mean; Fig. 4 CV trend, doi:10.3758/APP.72.1.179",
        numpy=np.__version__))


def main():
    from plotting.m7 import redraw_figures
    args = options("m7", parallel=True)
    compute(args.out, args.workers)
    redraw_figures(args.out/"data", args.out/"figures")


if __name__ == "__main__":
    main()
