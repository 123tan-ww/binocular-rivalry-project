"""M6.6：改变预先标定的参考差值，检验连续反转是否依赖准确中心。"""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .common import options
from .m6_4_closed_loop import (BLOCK, DRAWS, FOCUS, RNG, aggregate, m3, reference_centers, run)
from rivalry.io import write_csv, write_json


SEEDS = tuple(range(11101, 11113))
FACTORS = (.8, 1., 1.2)
SCALES = (-1., 0., 1., 1.5)


def compute(out, workers):
    centers = reference_centers()
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    scores, summary = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def episodes():
            for factor in FACTORS:
                jobs = [(g, sigma, seed, scale, centers[g]*factor, 1) for g, sigma, _ in FOCUS
                        for scale in SCALES for seed in SEEDS]
                batch = []
                for rows, stats in pool.map(run, jobs):
                    batch.extend(stats)
                    yield from (dict(factor=factor, **r) for r in rows)
                scores.extend(dict(factor=factor, **r) for r in batch)
                summary.extend(dict(factor=factor, **r) for r in aggregate(batch))
                print(f"center factor={factor}", flush=True)
        write_csv(data/"episodes.csv", list(episodes()))
    write_csv(data/"by_seed.csv", scores)
    write_csv(data/"summary.csv", summary)
    write_json(out/"settings.json", dict(
        seeds=SEEDS, scales=SCALES, factors=FACTORS, centers=centers, focus=FOCUS, seconds=BLOCK,
        step=m3.COARSE_STEP, seconds_per_unit=m3.UNIT_SECONDS, burn_seconds=m3.BURN_SECONDS,
        tau_noise=m3.TAU_NOISE, threshold=m3.THRESHOLD, initial=m3.INITIAL, model=m3.SFA_PARAMETERS,
        drive=m3.DRIVE, bootstrap_seed=RNG, draws=DRAWS, numpy=np.__version__))


def main():
    from plotting.m6_continuous import redraw_centers
    args = options("m6_6", parallel=True)
    compute(args.out, args.workers)
    redraw_centers(args.out/"data", args.out/"figures")


if __name__ == "__main__":
    main()
