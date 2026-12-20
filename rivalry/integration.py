"""两种确定性模型共用的数值积分和轨迹采样。"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class SolverOptions:
    rtol: float = 1e-8
    atol: float = 1e-10
    max_step: float = 2.0
    sample_step: float = 0.5

    def __post_init__(self):
        values = (self.rtol, self.atol, self.max_step, self.sample_step)
        if not np.all(np.isfinite(values)) or min(values) <= 0:
            raise ValueError("Solver tolerances and steps must be finite and positive")


@dataclass
class Trajectory:
    t: np.ndarray
    state: np.ndarray
    dense: object
    success: bool
    message: str
    evaluations: int

    @property
    def u(self):
        return self.state[:, :2]

    @property
    def slow(self):
        return self.state[:, 2:]


def integrate(rates, params, inputs, initial_state, duration, options=SolverOptions(), *, dimension=4):
    """inputs 为两侧的常量输入，或按时间返回两侧输入的函数。"""
    state = np.asarray(initial_state, dtype=float)
    if state.shape != (dimension,) or not np.all(np.isfinite(state) & (state >= 0) & (state <= 1)):
        raise ValueError(f"Expected {dimension} initial state values in [0, 1]")
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be finite and positive")

    if callable(inputs):
        def rhs(time, y):
            drives = inputs(time)
            if np.shape(drives) != (2,) or not np.all(np.isfinite(drives)):
                raise ValueError("Expected two finite drives from the input schedule")
            return rates(y, drives, params)
    else:
        if np.shape(inputs) != (2,) or not np.all(np.isfinite(inputs)):
            raise ValueError("Expected two finite constant drives")

        def rhs(_time, y):
            return rates(y, inputs, params)

    sol = solve_ivp(rhs, (0, duration), state, method="DOP853", dense_output=True,
                    rtol=options.rtol, atol=options.atol, max_step=options.max_step)
    end = sol.t[-1]
    # max_step 限制求解器步长，sample_step 只控制输出采样间隔。换手时刻还可用 sol.sol 细化。
    sample_times = np.arange(0, end, options.sample_step)
    sample_times = np.append(sample_times[sample_times < end], end)
    sample_states = sol.sol(sample_times).T
    return Trajectory(sample_times, sample_states, sol.sol, sol.success, sol.message, sol.nfev)
