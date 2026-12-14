"""突触抑郁模型 Depression-LC，见 Shpiro 等（2007）式 (3)。"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from ..integration import SolverOptions, integrate

SLOW_VARIABLE = "d"


@dataclass(frozen=True)
class Parameters:
    beta: float = .6
    gamma: float = .3
    k: float = .1
    theta: float = .1
    tau_d: float = 150

    def __post_init__(self):
        if not np.all(np.isfinite((self.beta, self.gamma, self.k, self.theta, self.tau_d))):
            raise ValueError("Depression-LC parameters must be finite")
        if min(self.beta, self.gamma) < 0 or min(self.k, self.tau_d) <= 0:
            raise ValueError("Expected nonnegative inhibition and depression; positive k and tau_d")


def rates(state, inputs, p):
    """按 (u1, u2, d1, d2) 的顺序返回两侧活动与可用突触资源的变化率。"""
    u1, u2, d1, d2 = state
    i1, i2 = inputs
    # d1 表示群体 1 发出抑制时可用的资源，因此它影响群体 2 收到的抑制。
    target1 = expit((i1 - p.beta * u2 * d2 - p.theta) / p.k)
    target2 = expit((i2 - p.beta * u1 * d1 - p.theta) / p.k)
    return np.array((
        target1 - u1, target2 - u2,
        (1 - d1 - p.gamma * u1 * d1) / p.tau_d,
        (1 - d2 - p.gamma * u2 * d2) / p.tau_d,
    ))


def jacobian(state, inputs, p):
    u1, u2, d1, d2 = state
    s1, s2 = rates(state, inputs, p)[:2] + np.asarray(state)[:2]
    s1, s2 = s1 * (1 - s1) / p.k, s2 * (1 - s2) / p.k
    return np.array([
        [-1, -p.beta * d2 * s1, 0, -p.beta * u2 * s1],
        [-p.beta * d1 * s2, -1, -p.beta * u1 * s2, 0],
        [-p.gamma * d1 / p.tau_d, 0, -(1 + p.gamma * u1) / p.tau_d, 0],
        [0, -p.gamma * d2 / p.tau_d, 0, -(1 + p.gamma * u2) / p.tau_d],
    ])


def symmetric_equilibrium(drive, p):
    def residual(q):
        return q - expit((drive - p.beta * q / (1 + p.gamma * q) - p.theta) / p.k)

    q = brentq(residual, 0, 1, xtol=1e-14)
    available = 1 / (1 + p.gamma * q)
    return np.array((q, q, available, available))


def simulate(params, inputs, initial_state, duration, options=SolverOptions()):
    return integrate(rates, params, inputs, initial_state, duration, options)
