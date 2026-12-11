"""M3: OU-driven simulations with separate dominance durations and full cycles."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import groupby
from math import exp

import numpy as np
from scipy.signal import lfilter

from run_m1 import make_job, run_point
from rivalry import adaptation
from rivalry.metrics import Switches, detect_switches, summarize_dominance
from .common import options, settings, write_csv, write_json

import matplotlib.pyplot as plt


UNIT_SECONDS = .01
BURN_SECONDS = 20
TAU_NOISE = 10
COARSE_STEP = .1
NOISE_LEVELS = (.06, .12)
SEEDS = (3101, 3102, 3103, 3104, 3105, 3106)
DRIVE = .6
THRESHOLD = .02
INITIAL = (.6, .4, .5, .5)
TARGET_EPISODES = 150
OSC_CANDIDATES = (.40, .45, .50, .55)


def model_params(g):
    return adaptation.Parameters(beta=1, g=g, k=.1, theta=0, tau_a=200)


def choose_baselines(output):
    config = settings()
    template = make_job(config, "SFA 2009 no noise", 1, DRIVE)
    rows = []
    for g in (.10, .30, *OSC_CANDIDATES):
        row = run_point(replace(template, params=model_params(g)))
        rows.append(row)
        if g >= .4 and row["state"] == "OSC":
            break
    write_csv(output / "deterministic_baselines.csv", rows)
    if rows[0]["state"] != "WTA" or rows[-1]["state"] != "OSC":
        raise RuntimeError("M3 requires both a stable WTA and a stable oscillatory baseline")
    return [rows[0], rows[1], rows[-1]]


def ou_noise(seed, sigma, step, count):
    """Sample stationary independent OU processes using their exact discrete transition."""
    rng = np.random.default_rng(seed)
    rho = exp(-step / TAU_NOISE)
    gaussian = rng.standard_normal((count, 2))
    gaussian[1:] *= sigma * np.sqrt(-np.expm1(-2 * step / TAU_NOISE))
    gaussian[0] *= sigma
    return lfilter([1.], [1., -rho], gaussian, axis=0)


def logistic(x):
    if x >= 0:
        return 1 / (1 + exp(-x))
    odds = exp(x)
    return odds / (1 + odds)


def integrate_path(g, step, noise):
    """Forward Euler for the firing-rate equations at the sampled OU input."""
    u1, u2, a1, a2 = INITIAL
    activity = np.empty((len(noise), 2))
    activity[0] = (u1, u2)
    adapt_step = step / 200
    for i, (n1, n2) in enumerate(noise[:-1], start=1):
        f1 = logistic(10 * (DRIVE-u2-g*a1+n1))
        f2 = logistic(10 * (DRIVE-u1-g*a2+n2))
        a1 += adapt_step * (u1-a1)
        a2 += adapt_step * (u2-a2)
        u1 += step * (f1-u1)
        u2 += step * (f2-u2)
        activity[i] = (u1, u2)
    return activity


def confirmed_switches(time, activity, threshold):
    """A side is confirmed only after its activity advantage crosses its threshold."""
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
    noise = ou_noise(seed, sigma, COARSE_STEP, count)
    activity = integrate_path(g, COARSE_STEP, noise)
    time, result = analyze(activity, COARSE_STEP, seconds)
    assert np.min(activity) >= 0 and np.max(activity) <= 1
    example = None
    if seed == SEEDS[0]:
        indices = np.flatnonzero((time >= 0) & (time <= 35))[::10]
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
    return pooled


def precision_case(job):
    g, sigma, seed = job
    seconds = 300
    fine_step = COARSE_STEP / 2
    count = int(round((seconds+BURN_SECONDS)/(UNIT_SECONDS*fine_step))) + 1
    noise = ou_noise(seed, sigma, fine_step, count)
    check = dict(g=g, sigma=sigma, seed=seed, seconds=seconds, noise_path="shared OU path")
    for label, step, path in (("coarse", COARSE_STEP, noise[::2]), ("fine", fine_step, noise)):
        _, summary = analyze(integrate_path(g, step, path), step, seconds)
        confirmed = summary["confirmed"]
        check.update({label+"_switches": confirmed["events"], label+"_mean": confirmed["mean"],
                      label+"_cv": confirmed["cv"]})
    return check


def plot_examples(samples, baselines, output):
    fig, axes = plt.subplots(len(baselines), 3, figsize=(12, 6.9), sharex=True, sharey=True,
                            layout="constrained")
    noisy = {(job[0], job[1]): data for job, _, data in samples if data is not None}
    for i, row in enumerate(baselines):
        g = row["g"]
        times = np.linspace(0, 35, 1600)
        trace = adaptation.simulate(model_params(g), (DRIVE, DRIVE), INITIAL, (35+BURN_SECONDS)/UNIT_SECONDS)
        clean = np.column_stack((times, trace.dense((times+BURN_SECONDS)/UNIT_SECONDS)[:2].T))
        for j, (sigma, data) in enumerate(((0, clean), *[(s, noisy[g,s]) for s in NOISE_LEVELS])):
            ax = axes[i, j]
            for side, color in ((1, "#305689"), (2, "#b45745")):
                ax.plot(data[:, 0], data[:, side], color=color, lw=1)
            ax.grid(alpha=.16)
            ax.set_ylim(-.02, 1.02)
            if i == 0:
                ax.set_title(f"Noise σ = {sigma:g}")
            if j == 0:
                ax.set_ylabel(f"g = {g:g} · {row['state']}\nActivity")
    for ax in axes[-1]:
        ax.set_xlabel("Time since end of burn-in (s)")
    fig.savefig(output / "noise_examples.png", dpi=160)
    plt.close(fig)


def plot_distributions(samples, baselines, output):
    fig, axes = plt.subplots(1, len(baselines), figsize=(11, 3.9), sharey=True, layout="constrained")
    for ax, baseline in zip(axes, baselines):
        g = baseline["g"]
        for sigma, color in zip(NOISE_LEVELS, ("#38688f", "#b35d38")):
            values = np.sort(np.concatenate([r["confirmed"]["durations"] for job, r, _ in samples
                                              if job[:2] == (g, sigma)]))
            if len(values):
                ax.step(values, np.arange(1, len(values)+1)/len(values), where="post", color=color,
                        label=f"σ={sigma:g}, n={len(values)}")
            else:
                ax.plot([], [], color=color, label=f"σ={sigma:g}, n=0")
        ax.set(title=f"g = {g:g} · {baseline['state']}", xlabel="Single dominance duration (s)", ylim=(0, 1.03))
        ax.grid(alpha=.18)
        ax.legend(loc="lower right", frameon=False, fontsize=8)
    axes[0].set_ylabel("Cumulative fraction")
    fig.savefig(output / "dominance_distributions.png", dpi=170)
    plt.close(fig)


def main():
    args = options("m3", parallel=True)
    baselines = choose_baselines(args.out)
    print("M3 zero-noise states:", [(r["g"], r["state"]) for r in baselines], flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        samples = collect_trials(executor, baselines)
        checks = list(executor.map(precision_case, [(r["g"], .12, seed) for r in baselines for seed in SEEDS[:3]]))
    write_csv(args.out / "step_size_comparison.csv", checks)
    pooled = save_statistics(samples, baselines, args.out)
    plot_examples(samples, baselines, args.out)
    plot_distributions(samples, baselines, args.out)
    write_json(args.out / "settings.json", dict(model="Shpiro 2009 DIRI-SFA", drive=DRIVE, beta=1, theta=0,
               k=.1, tau_a=200, tau_n=TAU_NOISE, seconds_per_unit=UNIT_SECONDS, burn_seconds=BURN_SECONDS,
               dt=COARSE_STEP, sigmas=NOISE_LEVELS, seeds=SEEDS, initial=INITIAL, threshold=THRESHOLD,
               noise_update="stationary exact OU", rate_update="forward Euler", minimum_episodes=TARGET_EPISODES,
               chosen_baselines=[dict(g=r["g"], state=r["state"]) for r in baselines]))
    print(f"M3 completed: {len(samples)} stochastic trials, {len(pooled)} summaries.", flush=True)


if __name__ == "__main__":
    main()
