"""Deterministic Adaptation-LC, Shpiro et al. (2007), Eq. (4)."""

from dataclasses import dataclass
from math import log, pi, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from .integration import SolverOptions, Trajectory, integrate

SLOW_VARIABLE = "a"


@dataclass(frozen=True)
class Parameters:
    beta: float
    g: float = 0.5
    k: float = 0.1
    theta: float = 0.2
    tau_a: float = 100.0

    def __post_init__(self):
        values = (self.beta, self.g, self.k, self.theta, self.tau_a)
        if not np.all(np.isfinite(values)) or min(self.beta, self.g) < 0:
            raise ValueError("Expected finite parameters and nonnegative inhibition and adaptation")
        if self.k <= 0 or self.tau_a <= 0:
            raise ValueError("k and tau_a must be positive")


def rates(state, inputs, p):
    """Evaluate the RHS with state order (u1, u2, a1, a2)."""
    u1, u2, a1, a2 = state
    i1, i2 = inputs
    s1 = expit((i1 - p.beta * u2 - p.g * a1 - p.theta) / p.k)
    s2 = expit((i2 - p.beta * u1 - p.g * a2 - p.theta) / p.k)
    return np.array((s1 - u1, s2 - u2, (u1 - a1) / p.tau_a, (u2 - a2) / p.tau_a))


def jacobian(state, inputs, p):
    s1, s2 = rates(state, inputs, p)[:2] + np.asarray(state)[:2]
    s1, s2 = s1 * (1 - s1) / p.k, s2 * (1 - s2) / p.k
    inv_tau = 1 / p.tau_a
    return np.array([
        [-1, -p.beta * s1, -p.g * s1, 0],
        [-p.beta * s2, -1, 0, -p.g * s2],
        [inv_tau, 0, -inv_tau, 0],
        [0, inv_tau, 0, -inv_tau],
    ])


def symmetric_equilibrium(drive, p):
    """Solve in net-input coordinates, including saturating stimuli."""
    def residual(net):
        return net + (p.beta + p.g) * expit((net - p.theta) / p.k) - drive

    net = brentq(residual, drive - p.beta - p.g, drive, xtol=1e-14)
    return np.full(4, expit((net - p.theta) / p.k))


def hopf_reference(p):
    """Return (low input, high input, limiting period) for the local Hopf pair."""
    if p.beta == 0:
        return None
    slope = (1 + 1 / p.tau_a) / p.beta
    discriminant = 1 - 4 * p.k * slope
    determinant = (1 + (p.g - p.beta) * slope) / p.tau_a
    if discriminant <= 0 or determinant <= 0:
        return None
    low = 2 * p.k * slope / (1 + sqrt(discriminant))
    lower_drive = p.theta + p.k * log(low / (1 - low)) + (p.beta + p.g) * low
    upper_drive = 2 * p.theta + p.beta + p.g - lower_drive
    return lower_drive, upper_drive, 2 * pi / sqrt(determinant)


def simulate(params, inputs, initial_state, duration, options=SolverOptions()):
    """Integrate the deterministic Adaptation-LC equations."""
    return integrate(rates, params, inputs, initial_state, duration, options)
