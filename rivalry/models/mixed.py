"""带自身适应和突触资源消耗的双群体模型。"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from ..integration import SolverOptions, integrate


@dataclass(frozen=True)
class Parameters:
    beta: float = .6
    g: float = .5
    gamma: float = .3
    k: float = .1
    theta: float = .2
    tau_a: float = 100.
    tau_d: float = 150.

    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all():
            raise ValueError("Expected finite parameters")
        if min(self.beta, self.g, self.gamma) < 0 or min(self.k, self.tau_a, self.tau_d) <= 0:
            raise ValueError("Invalid gain or time constant")


def rates(state, inputs, p):
    """顺序为 u_A, u_B, a_A, a_B, d_A, d_B。d 作用在发往对侧的抑制上。"""
    u, v, a, b, d, e = state
    ia, ib = inputs
    f = expit((ia - p.beta*v*e - p.g*a - p.theta)/p.k)
    q = expit((ib - p.beta*u*d - p.g*b - p.theta)/p.k)
    return np.array((f-u, q-v, (u-a)/p.tau_a, (v-b)/p.tau_a,
                     (1-d-p.gamma*u*d)/p.tau_d, (1-e-p.gamma*v*e)/p.tau_d))


def symmetric_equilibrium(drive, p):
    def residual(u):
        net = drive - p.beta*u/(1+p.gamma*u) - p.g*u - p.theta
        return u - expit(net/p.k)

    u = brentq(residual, 0, 1)
    d = 1/(1+p.gamma*u)
    return np.array([u, u, u, u, d, d])


def jacobian(state, inputs, p):
    u, v, _, _, d, e = state
    f, q = rates(state, inputs, p)[:2] + np.asarray(state[:2])
    x, y = f*(1-f)/p.k, q*(1-q)/p.k
    a, b = 1/p.tau_a, 1/p.tau_d
    return np.array([
        [-1, -p.beta*e*x, -p.g*x, 0, 0, -p.beta*v*x],
        [-p.beta*d*y, -1, 0, -p.g*y, -p.beta*u*y, 0],
        [a, 0, -a, 0, 0, 0], [0, a, 0, -a, 0, 0],
        [-p.gamma*d*b, 0, 0, 0, -(1+p.gamma*u)*b, 0],
        [0, -p.gamma*e*b, 0, 0, 0, -(1+p.gamma*v)*b],
    ])


def simulate(params, inputs, initial_state, duration, options=SolverOptions()):
    return integrate(rates, params, inputs, initial_state, duration, options, dimension=6)
