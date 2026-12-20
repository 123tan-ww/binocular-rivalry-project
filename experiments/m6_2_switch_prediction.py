"""M6.2：只用交接时可得的状态预测下一段；按整条轨迹留出测试种子。"""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations_with_replacement

import numpy as np

from rivalry.io import write_csv, write_json
from . import m3_noise_and_adaptation as m3
from . import m6_switch_replay as replay
from .common import options
from .m6_1_adaptation_components import NEW_SEEDS, components
from .m6_serial_correlation import FOCUS


TRAIN = tuple(m3.SEEDS) + NEW_SEEDS
TEST = tuple(range(8101, 8125))
BOOT_SEED, DRAWS = 620, 10000
ACTIVITY = ("d", "s", "u_old", "u_new")
STATE = ACTIVITY + ("noise_old", "noise_new")
FEATURES = {
    "mean": (), "prev": ("prev_s",), "s": ("s",), "d": ("d",),
    "d_prev": ("d", "prev_s"), "activity": ACTIVITY,
    "state": STATE, "state_prev": STATE + ("prev_s",),
}
# 每项按“前者的误差减去后者的误差”定义，正值表示换成后者更准。
CONTRASTS = (("mean", "prev"), ("mean", "d"), ("prev", "d"), ("d", "d_prev"),
             ("d", "activity"), ("activity", "state"), ("state", "state_prev"))


def extract(job):
    g, sigma, seed = job
    side, times, u, a, noise_at_step, offset, _ = replay.switch_states(g, sigma, seed)
    # 预测点为确认交接的第一个网格点。只读这一刻的 OU 状态，不取后面的创新量。
    noise = noise_at_step(0)
    d, s = components(a)
    if not len(d) or np.any((offset < 0) | (offset > replay.DT)) or np.any(times[1:] <= offset):
        raise ValueError(f"交接状态或时间异常 {job}")
    return [dict(g=g, sigma=sigma, seed=seed, split="train" if seed in TRAIN else "test",
                 episode=i+1, old_side=side[i], prev_s=times[i], next_s=times[i+1],
                 elapsed_s=offset[i], d=d[i], s=s[i], u_old=u[i, 0], u_new=u[i, 1],
                 noise_old=noise[i, 0], noise_new=noise[i, 1]) for i in range(len(d))]


def design(cols, features, degree):
    """固定基函数，无需用测试集选结点或标准化。"""
    names = ["intercept", *features]
    values = [np.ones(len(cols["elapsed_s"])), *(cols[k] for k in features)]
    if degree == 2:
        for a, b in combinations_with_replacement(features, 2):
            names.append(a+"*"+b)
            values.append(cols[a]*cols[b])
    return names, np.column_stack(values)


def predict(train, test, features, degree):
    names, x = design(train, features, degree)
    target = train["next_s"] - train["elapsed_s"]
    weights, _, rank, _ = np.linalg.lstsq(x, target, rcond=None)
    if rank != len(names):
        raise ValueError(f"设计矩阵列不独立 {features}")
    _, z = design(test, features, degree)
    remaining = z @ weights
    return (np.maximum(remaining, 0) + test["elapsed_s"], dict(zip(names, weights, strict=True)),
            remaining < 0)


def paired_gain(before, after, indices):
    gain = 1000 * (before-after)
    lo, hi = np.quantile(gain[indices].mean(axis=1), [.025, .975])
    return dict(gain_ms=gain.mean(), lo_ms=lo, hi_ms=hi, improved=int((gain > 0).sum()))


def evaluate(runs, g, sigma, output):
    def columns(seeds):
        rows = [event for seed in seeds for event in runs[seed]]
        return {key: np.array([r[key] for r in rows]) for key in rows[0]}

    train, test = columns(TRAIN), columns(TEST)
    forecasts = [dict(g=g, sigma=sigma, seed=r["seed"], episode=r["episode"], next_s=r["next_s"])
                 for seed in TEST for r in runs[seed]]
    indices = np.random.default_rng(BOOT_SEED).integers(len(TEST), size=(DRAWS, len(TEST)))
    masks = [test["seed"] == seed for seed in TEST]
    for degree in (1, 2):
        base = dict(g=g, sigma=sigma, degree=degree)
        errors = {}
        for model, features in FEATURES.items():
            pred, weights, clipped = predict(train, test, features, degree)
            for term, value in weights.items():
                output["weights"].append(dict(**base, model=model, term=term, weight=value))
            for row, estimate in zip(forecasts, pred, strict=True):
                row[f"p{degree}_{model}"] = estimate
            residual = pred-test["next_s"]
            rmse = np.array([np.sqrt(np.mean(residual[m]**2)) for m in masks])
            mae = np.array([np.mean(np.abs(residual[m])) for m in masks])
            errors[model] = rmse
            for j, seed in enumerate(TEST):
                output["by_seed"].append(dict(**base, model=model, seed=seed, pairs=masks[j].sum(),
                                              rmse_s=rmse[j], mae_s=mae[j]))
            output["summary"].append(dict(**base, model=model, train_pairs=len(train["seed"]),
                                          test_pairs=len(pred), test_seeds=len(TEST), clipped=clipped.sum(),
                                          rmse_s=rmse.mean(), mae_s=mae.mean(),
                                          gain_vs_mean_ms=1000*(errors["mean"]-rmse).mean()))
        for before, after in CONTRASTS:
            output["contrasts"].append(dict(**base, before=before, after=after, seeds=len(TEST),
                                            **paired_gain(errors[before], errors[after], indices)))
    output["predictions"].extend(forecasts)


def compute(out, workers):
    (out / "data").mkdir(parents=True, exist_ok=True)
    if len(set(TRAIN + TEST)) != len(TRAIN + TEST):
        raise ValueError("训练和测试种子必须互斥且无重复")
    output = {k: [] for k in ("switches", "predictions", "by_seed", "summary", "contrasts", "weights")}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for g, sigma, detector in FOCUS:
            if detector != "confirmed":
                raise ValueError("要求 confirmed 交接判据")
            jobs = [(g, sigma, seed) for seed in TRAIN + TEST]
            runs = dict(zip(TRAIN+TEST, pool.map(extract, jobs), strict=True))
            for events in runs.values():
                output["switches"].extend(events)
            evaluate(runs, g, sigma, output)
            print(f"g={g} train={sum(len(runs[s]) for s in TRAIN)} test={sum(len(runs[s]) for s in TEST)}",
                  flush=True)
    for key, rows in output.items():
        write_csv(out / "data" / (key+".csv"), rows)
    write_json(out / "settings.json", dict(
        focus=FOCUS, train=TRAIN, test=TEST, features=FEATURES, degrees=[1, 2],
        target="OLS remaining seconds at first confirmed grid point; nonnegative + elapsed_s",
        scoring="mean of per-seed RMSE and MAE, seconds", contrast="paired RMSE decrease, milliseconds",
        bootstrap="paired test seeds, percentile 95%, fixed fits", draws=DRAWS, bootstrap_seed=BOOT_SEED,
        step=m3.COARSE_STEP, seconds_per_unit=m3.UNIT_SECONDS, burn_seconds=m3.BURN_SECONDS,
        observation_seconds=replay.SECONDS, initial=m3.INITIAL, drive=m3.DRIVE,
        threshold=m3.THRESHOLD, tau_noise=m3.TAU_NOISE, model=m3.SFA_PARAMETERS, numpy=np.__version__))


def main():
    from plotting.m6_2 import redraw_figures
    args = options("m6_2", parallel=True)
    compute(args.out, args.workers)
    redraw_figures(args.out / "data", args.out / "figures")


if __name__ == "__main__":
    main()
