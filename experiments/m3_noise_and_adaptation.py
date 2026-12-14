"""M3：给适应模型持续叠加随机输入，测量每次主导时长和相对波动。"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import groupby
from math import exp

import numpy as np

from rivalry.io import read_csv, write_csv, write_json
from .common import options, settings
from .simulation import make_job, run_point
from plotting.m3 import plot_distributions, plot_examples
from rivalry.dominance import Switches, detect_switches, summarize_dominance
from rivalry.models import adaptation
from rivalry.noise import ou_noise


# Shpiro 等（2009）将一个模型时间单位标定为 10 ms。分析和作图都用秒。
UNIT_SECONDS = .01
BURN_SECONDS = 20
EXAMPLE_SECONDS = 35
TAU_NOISE = 10
COARSE_STEP = .1
NOISE_LEVELS = (.06, .12)
SEEDS = (3101, 3102, 3103, 3104, 3105, 3106)
DRIVE = .6
THRESHOLD = .02
INITIAL = (.6, .4, .5, .5)
TARGET_EPISODES = 150
OSC_CANDIDATES = (.40, .45, .50, .55)
SFA_PARAMETERS = dict(beta=1, theta=0, k=.1, tau_a=200)


def model_params(g):
    return adaptation.Parameters(g=g, **SFA_PARAMETERS)


def choose_baselines(output):
    config = settings()
    template = make_job(config, "SFA 2009 no noise", SFA_PARAMETERS["beta"], DRIVE)
    rows = []
    # 保留论文的两个示例，再沿候选值寻找一个能自行交替的无噪声对照。
    for g in (.10, .30, *OSC_CANDIDATES):
        row = run_point(replace(template, params=model_params(g)))
        rows.append(row)
        if g >= .4 and row["state"] == "OSC":
            break
    write_csv(output / "deterministic_baselines.csv", rows)
    if rows[0]["state"] != "WTA" or rows[-1]["state"] != "OSC":
        raise RuntimeError("M3 requires both a stable WTA and a stable oscillatory baseline")
    return [rows[0], rows[1], rows[-1]]


def logistic(x):
    if x >= 0:
        return 1 / (1 + exp(-x))
    odds = exp(x)
    return odds / (1 + odds)


def integrate_path(g, step, noise):
    """用前向欧拉法同时更新两侧活动与适应，噪声在每个时间步进入净输入。"""
    params = model_params(g)
    u1, u2, a1, a2 = INITIAL
    activity = np.empty((len(noise), 2))
    activity[0] = (u1, u2)
    adapt_step = step / params.tau_a
    gain = 1 / params.k
    for i, (n1, n2) in enumerate(noise[:-1], start=1):
        f1 = logistic(gain * (DRIVE - params.beta * u2 - g * a1 + n1 - params.theta))
        f2 = logistic(gain * (DRIVE - params.beta * u1 - g * a2 + n2 - params.theta))
        a1 += adapt_step * (u1-a1)
        a2 += adapt_step * (u2-a2)
        u1 += step * (f1-u1)
        u2 += step * (f2-u2)
        activity[i] = (u1, u2)
    return activity


def confirmed_switches(time, activity, threshold):
    """活动差从一侧的阈值跨到另一侧才确认换手，避免在零附近重复计数。"""
    delta = activity[:, 0] - activity[:, 1]
    reached = np.flatnonzero(np.abs(delta) >= threshold)
    signs = np.sign(delta[reached])
    next_indices = reached[1:][signs[:-1] != signs[1:]]
    target = threshold * np.sign(delta[next_indices])
    previous = next_indices - 1
    fraction = (target-delta[previous])/(delta[next_indices]-delta[previous])
    times = time[previous] + fraction * (time[next_indices]-time[previous])
    return Switches(times, np.where(delta[next_indices] > 0, 1, 2))


def cv(values):
    return float(np.std(values, ddof=1) / np.mean(values)) if len(values) >= 2 else None


def analyze(activity, step, seconds):
    time = np.arange(len(activity)) * step * UNIT_SECONDS - BURN_SECONDS
    results = {}
    # 两个判据都只统计首尾两次换手均落在观察窗内的完整主导段。
    for method, events in (("zero", detect_switches(time, activity)),
                           ("confirmed", confirmed_switches(time, activity, THRESHOLD))):
        summary = summarize_dominance(events, 0, seconds)
        durations = summary["durations"]
        results[method] = dict(events=summary["count"], durations=durations, sides=summary["duration_side"],
                               mean=float(np.mean(durations)) if len(durations) else None,
                               cv=cv(durations), left_censored=summary["left_censored"],
                               right_censored=summary["right_censored"])
    return time, results


def trial(job):
    g, sigma, seed, seconds = job
    count = int(round((seconds+BURN_SECONDS)/(UNIT_SECONDS*COARSE_STEP))) + 1
    noise = ou_noise(seed, sigma, COARSE_STEP, count, tau=TAU_NOISE)
    activity = integrate_path(g, COARSE_STEP, noise)
    time, result = analyze(activity, COARSE_STEP, seconds)
    assert np.min(activity) >= 0 and np.max(activity) <= 1
    example = None
    if seed == SEEDS[0]:
        indices = np.flatnonzero((time >= 0) & (time <= EXAMPLE_SECONDS))[::10]
        example = np.column_stack((time[indices], activity[indices]))
    return job, result, example


def collect_trials(executor, baselines):
    jobs = [(row["g"], sigma, seed, 300) for row in baselines for sigma in NOISE_LEVELS for seed in SEEDS]
    samples = []
    for (g, sigma), group in groupby(executor.map(trial, jobs), key=lambda item: item[0][:2]):
        runs = list(group)
        if sum(len(run[1]["confirmed"]["durations"]) for run in runs) < TARGET_EPISODES:
            runs = list(executor.map(trial, [(g, sigma, seed, 600) for seed in SEEDS]))
        samples.extend(runs)
        print(f"M3 g={g:g}, sigma={sigma:g}: {sum(r[1]['confirmed']['events'] for r in runs)} confirmed switches", flush=True)
    return samples


def save_statistics(samples, baselines, output):
    baseline_states = {r["g"]: r["state"] for r in baselines}
    per_seed, episodes, pooled = [], [], []
    for (g, sigma), group in groupby(samples, key=lambda item: item[0][:2]):
        runs = list(group)
        for method in ("zero", "confirmed"):
            result_set = []
            for (_, _, seed, seconds), result, _ in runs:
                r = result[method]
                base = dict(g=g, sigma=sigma, seed=seed, detector=method, baseline=baseline_states[g])
                row = dict(**base, seconds=seconds, switches=r["events"], n=len(r["durations"]),
                           mean_seconds=r["mean"], cv=r["cv"], left_censored=r["left_censored"],
                           right_censored=r["right_censored"])
                result_set.append(row)
                per_seed.append(row)
                for n, (duration, side) in enumerate(zip(r["durations"], r["sides"]), 1):
                    episodes.append(dict(**base, episode=n, side=int(side), duration_seconds=float(duration)))
            # 合并各条轨迹的完整主导段后再计算 CV，每个主导段贡献一次。
            all_d = np.concatenate([r[1][method]["durations"] for r in runs])
            means = [r["mean_seconds"] for r in result_set if r["mean_seconds"] is not None]
            observed_cv = [r["cv"] for r in result_set if r["cv"] is not None]
            pooled.append(dict(g=g, sigma=sigma, baseline=baseline_states[g], detector=method, seeds=len(runs),
                               seconds=sum(r["seconds"] for r in result_set), n=len(all_d),
                               no_switch_seeds=sum(r["switches"] == 0 for r in result_set),
                               mean_seconds=float(np.mean(all_d)) if len(all_d) else None, cv=cv(all_d),
                               median_seconds=float(np.median(all_d)) if len(all_d) else None,
                               seed_mean_min=min(means, default=None), seed_mean_max=max(means, default=None),
                               seed_cv_min=min(observed_cv, default=None), seed_cv_max=max(observed_cv, default=None)))
    write_csv(output / "per_seed.csv", per_seed)
    write_csv(output / "dominance_episodes.csv", episodes)
    write_csv(output / "summary_statistics.csv", pooled)
    return pooled, episodes


def precision_case(job):
    g, sigma, seed = job
    seconds = 300
    fine_step = COARSE_STEP / 2
    count = int(round((seconds+BURN_SECONDS)/(UNIT_SECONDS*fine_step))) + 1
    noise = ou_noise(seed, sigma, fine_step, count, tau=TAU_NOISE)
    check = dict(g=g, sigma=sigma, seed=seed, seconds=seconds, noise_path="shared OU path")
    # 从同一条噪声路径隔点取样，避免把随机输入差异误当成步长效应。
    for label, step, path in (("coarse", COARSE_STEP, noise[::2]), ("fine", fine_step, noise)):
        _, summary = analyze(integrate_path(g, step, path), step, seconds)
        confirmed = summary["confirmed"]
        check.update({label+"_switches": confirmed["events"], label+"_mean": confirmed["mean"],
                      label+"_cv": confirmed["cv"]})
    return check


def draw_figures(samples, baselines, episodes, output):
    traces = {(job[0], job[1]): data for job, _, data in samples if data is not None}
    times = np.linspace(0, EXAMPLE_SECONDS, 1600)
    for row in baselines:
        g = row["g"]
        duration = (EXAMPLE_SECONDS + BURN_SECONDS) / UNIT_SECONDS
        trace = adaptation.simulate(model_params(g), (DRIVE, DRIVE), INITIAL, duration)
        activity = trace.dense((times + BURN_SECONDS) / UNIT_SECONDS)[:2].T
        traces[g, 0] = np.column_stack((times, activity))
    plot_examples(traces, baselines, NOISE_LEVELS, output)
    plot_distributions(episodes, baselines, NOISE_LEVELS, output)


def redraw_figures(data_dir, figures_dir):
    """用原始主导段画分布。示例轨迹未存入 CSV，仅用原种子重建图中展示的时间段。"""
    episodes = read_csv(data_dir / "dominance_episodes.csv")
    states = {float(row["g"]): row["baseline"] for row in read_csv(data_dir / "summary_statistics.csv")}
    baselines = [dict(g=g, state=state) for g, state in states.items()]
    samples = [trial((g, sigma, SEEDS[0], EXAMPLE_SECONDS)) for g in states for sigma in NOISE_LEVELS]
    draw_figures(samples, baselines, episodes, figures_dir)


def main():
    args = options("m3", parallel=True)
    data_dir = args.out / "data"
    baselines = choose_baselines(data_dir)
    print("M3 zero-noise states:", [(r["g"], r["state"]) for r in baselines], flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        samples = collect_trials(executor, baselines)
        checks = list(executor.map(precision_case, [(r["g"], .12, seed) for r in baselines for seed in SEEDS[:3]]))
    write_csv(data_dir / "step_size_comparison.csv", checks)
    pooled, episodes = save_statistics(samples, baselines, data_dir)
    draw_figures(samples, baselines, episodes, args.out / "figures")
    write_json(args.out / "settings.json", dict(model="Shpiro 2009 DIRI-SFA", drive=DRIVE, **SFA_PARAMETERS,
               tau_n=TAU_NOISE, seconds_per_unit=UNIT_SECONDS, burn_seconds=BURN_SECONDS,
               dt=COARSE_STEP, sigmas=NOISE_LEVELS, seeds=SEEDS, initial=INITIAL, threshold=THRESHOLD,
               noise_update="stationary exact OU", rate_update="forward Euler", minimum_episodes=TARGET_EPISODES,
               chosen_baselines=[dict(g=r["g"], state=r["state"]) for r in baselines]))
    print(f"M3 completed: {len(samples)} stochastic trials, {len(pooled)} summaries.", flush=True)


if __name__ == "__main__":
    main()
