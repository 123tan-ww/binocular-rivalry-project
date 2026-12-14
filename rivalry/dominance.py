"""从两侧的活动轨迹提取切换时刻、完整主导段与交替周期。"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass
class Switches:
    t: np.ndarray
    side: np.ndarray  # 1 表示 u1−u2 由负变正，2 表示由正变负


def detect_switches(time, activity, interpolate=None):
    """两条曲线相交且高低互换时，才计一次切换。"""
    delta = activity[:, 0] - activity[:, 1]
    nonzero = np.flatnonzero(delta)
    change = np.flatnonzero(np.sign(delta[nonzero[:-1]]) != np.sign(delta[nonzero[1:]]))
    events = []
    sides = []
    for left, right in zip(nonzero[change], nonzero[change + 1]):
        if right > left + 1:
            crossing = (time[left + 1] + time[right - 1]) / 2
        elif interpolate is None:
            fraction = -delta[left] / (delta[right] - delta[left])
            crossing = time[left] + fraction * (time[right] - time[left])
        else:
            def difference(t):
                state = interpolate(t)
                return state[0] - state[1]

            crossing = brentq(difference, time[left], time[right], xtol=1e-11)
        events.append(crossing)
        sides.append(1 if delta[right] > 0 else 2)
    return Switches(np.asarray(events), np.asarray(sides, dtype=int))


def summarize_dominance(events, start, end):
    """只统计起点和终点都在观察窗内的主导段。"""
    mask = (start <= events.t) & (events.t <= end)
    times, sides = events.t[mask], events.side[mask]
    # A 开始主导到 B 接手为一段，再到 A 重新接手才是一整个周期。
    complete = sides[:-1] != sides[1:]
    return {
        "count": len(times), "observation_time": end - start,
        "durations": np.diff(times)[complete], "duration_side": sides[:-1][complete],
        "periods": {side: np.diff(times[sides == side]) for side in (1, 2)},
        "times": times, "sides": sides,
        "left_censored": len(times) == 0 or times[0] > start,
        "right_censored": len(times) == 0 or times[-1] < end,
    }
