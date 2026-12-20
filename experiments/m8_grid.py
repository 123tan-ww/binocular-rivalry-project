"""M8 等强输入预扫描。用列向量并行积分，只把两个步长都通过的点标成持续交替。"""
from itertools import product
from types import SimpleNamespace

import numpy as np

from rivalry.models import mixed

INITIAL = (.6, .4, .5, .5, 1., 1.)
TARGET = 300.
CASES = {"inhibition": (0., 0.), "adaptation": (.1, 0.),
         "depression": (0., .15), "mixed": (.1, .15)}
DRIVES = (.55, .56, .57)
GS = np.arange(13)/40
GAMMAS = np.arange(13)/20


def scan(jobs, h):
    """中点法，先积分 3000 单位，再检查后 4000 单位的交替。"""
    g, gamma, drive = np.array(jobs).T
    p = SimpleNamespace(**{**vars(mixed.Parameters()), "g": g, "gamma": gamma})
    s = np.repeat(np.array(INITIAL)[:, None], len(jobs), axis=1)
    inputs = (drive, drive)
    delta = np.empty((round(4000/h), len(jobs)))
    for i in range(-round(3000/h), len(delta)):
        mid = s + (.5*h)*mixed.rates(s, inputs, p)
        s += h*mixed.rates(mid, inputs, p)
        if i >= 0:
            delta[i] = s[0]-s[1]
    if not np.isfinite(delta).all() or np.max(np.abs(delta)) > 1:
        raise RuntimeError("Invalid scan")
    return [tail(d, h) for d in delta.T]


def tail(d, h):
    up = np.flatnonzero((d[:-1] <= 0) & (d[1:] > 0))[-7:]
    if len(up) < 7:
        return None
    t = h*(up - d[up]/(d[up+1]-d[up]))
    periods = np.diff(t)
    amps = np.array([np.ptp(d[i:j]) for i, j in zip(up, up[1:])])
    period = np.median(periods)
    if (amps.min() < .04 or np.ptp(amps) > .02*amps.mean()
            or np.ptp(periods) > .01*period or len(d)*h - t[-1] > 1.1*period):
        return None
    return float(period)


def calibration_scan():
    jobs = [(g, gamma, k/400) for g, gamma in list(CASES.values())[1:] for k in range(160, 361)]
    return [dict(g=g, gamma=gamma, drive=drive, period=t)
            for (g, gamma, drive), t in zip(jobs, scan(jobs, .4))]


def landscape():
    jobs = list(product(GS, GAMMAS, DRIVES))
    coarse, fine = scan(jobs, .4), scan(jobs, .2)
    rows = []
    for j, (g, gamma, drive) in enumerate(jobs):
        a, b = coarse[j], fine[j]
        ok = a is not None and b is not None and abs(a/b-1) < .005
        rows.append(dict(g=g, gamma=gamma, drive=drive, coarse=a, fine=b, period=b if ok else None,
                         rate=200/b if ok else None, confirmed=bool(ok)))
    for j in range(0, len(rows), 3):
        block = rows[j:j+3]
        trend = "unconfirmed"
        if all(r["confirmed"] for r in block):
            def direction(col):
                changes = -np.diff(np.log([r[col] for r in block]))
                if np.all(changes > .00005):
                    return "faster"
                if np.all(changes < -.00005):
                    return "slower"
                return "other"
            trend = direction("fine") if direction("coarse") == direction("fine") else "other"
        for row in block:
            row["trend"] = trend
    return rows
