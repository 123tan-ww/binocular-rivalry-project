"""根据轨迹末段和局部稳定性区分持续交替、共同活动和一侧持续占优。"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import root

from .dominance import Switches, detect_switches, summarize_dominance
from .models import adaptation


@dataclass(frozen=True)
class ClassificationOptions:
    steady_span: float = 1e-5
    residual: float = 1e-6
    symmetric_gap: float = 1e-4
    winner_gap: float = 1e-3
    oscillation_gap: float = 1e-4
    min_cycles: int = 6
    period_spread: float = 0.01
    amplitude_spread: float = 0.02


def classify_dynamics(trajectory, params, inputs, start, options=ClassificationOptions(), *, model=adaptation):
    """从 start 开始判读，周期和稳态的证据都不足时保留 UNRESOLVED。"""
    if not trajectory.success or not np.all(np.isfinite(trajectory.state)):
        return {"state": "FAILED", "reason": trajectory.message}
    rates, jacobian = model.rates, model.jacobian
    mask = trajectory.t >= start
    time, state = trajectory.t[mask], trajectory.state[mask]
    delta = state[:, 0] - state[:, 1]
    residual = float(np.max(np.abs(rates(state.T, inputs, params))))
    span = float(np.max(np.ptp(state, axis=0)))
    # 旧表的 a1、a2 列统一保留慢变量，在突触抑郁模型中记录的是 d1、d2。
    diagnosis = {
        "state": "UNRESOLVED", "reason": "insufficient periodic or steady-state evidence",
        "tail_residual": residual, "tail_span": span, "delta_min": float(min(delta)),
        "delta_max": float(max(delta)), "u1_min": float(min(state[:, 0])),
        "u1_max": float(max(state[:, 0])), "u2_min": float(min(state[:, 1])),
        "u2_max": float(max(state[:, 1])), "a1_min": float(min(state[:, 2])),
        "a1_max": float(max(state[:, 2])), "a2_min": float(min(state[:, 3])),
        "a2_max": float(max(state[:, 3])),
        "domain_error": float(max(0, -np.min(trajectory.state), np.max(trajectory.state) - 1)),
        "switch_count": 0,
    }
    if diagnosis["domain_error"] > 1e-8:
        return dict(diagnosis, state="FAILED", reason="state left the invariant domain")

    equal_input = inputs[0] == inputs[1]
    if equal_input:
        symmetric = model.symmetric_equilibrium(inputs[0], params)
        symmetric_eig = float(max(np.linalg.eigvals(jacobian(symmetric, inputs, params)).real))
        diagnosis.update(symmetric_rate=float(symmetric[0]), symmetric_eigenvalue=symmetric_eig)

    # 边界附近的缓慢变化可能像稳态，还要用雅可比矩阵特征值确认局部稳定。
    if residual <= options.residual and span <= options.steady_span:
        gap = abs(delta[-1])
        if equal_input and gap <= options.symmetric_gap and symmetric_eig < 0:
            if np.max(np.abs(state[-1] - symmetric)) <= options.symmetric_gap:
                level = "MID" if abs(symmetric[0] - 0.5) <= 1e-10 else ("LOW" if symmetric[0] < 0.5 else "HIGH")
                return dict(diagnosis, state=f"SIM_{level}", reason="stable symmetric equilibrium")
        if gap >= options.winner_gap:
            steady = root(rates, state[-1], args=(inputs, params), jac=jacobian)
            error = float(np.max(np.abs(rates(steady.x, inputs, params))))
            stability = float(max(np.linalg.eigvals(jacobian(steady.x, inputs, params)).real))
            near = np.max(np.abs(steady.x - state[-1])) <= options.symmetric_gap
            diagnosis.update(equilibrium_residual=error, equilibrium_eigenvalue=stability)
            if error <= 1e-8 and stability < 0 and near:
                label = "WTA" if equal_input else "ASYM_STEADY"
                return dict(diagnosis, state=label, reason="stable asymmetric equilibrium",
                            winner=1 if steady.x[0] > steady.x[1] else 2)

    if min(delta) >= -options.oscillation_gap or max(delta) <= options.oscillation_gap:
        return diagnosis

    events = detect_switches(time, state[:, :2], trajectory.dense)
    summary = summarize_dominance(events, start, time[-1])
    diagnosis["switch_count"] = summary["count"]
    rising = events.t[events.side == 1]
    if len(rising) <= options.min_cycles:
        return diagnosis

    rising = rising[-(options.min_cycles + 1):]
    cuts = np.searchsorted(time, rising)
    # 还要比较相邻周期的振幅，避免把逐渐衰减的振荡误判为稳定交替。
    amplitudes = np.array([np.ptp(delta[a:b]) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= 2])
    periods = np.diff(rising)
    period = float(np.median(periods))
    period_spread = float(np.ptp(periods) / period)
    if len(amplitudes) != options.min_cycles or np.mean(amplitudes) == 0:
        return diagnosis
    amplitude_spread = float(np.ptp(amplitudes) / np.mean(amplitudes))
    diagnosis.update(period_rel_spread=period_spread, amplitude_rel_spread=amplitude_spread)
    if period_spread > options.period_spread or amplitude_spread > options.amplitude_spread:
        return diagnosis

    if equal_input and symmetric_eig < 0 and np.ptp(delta) < 10 * options.oscillation_gap:
        return dict(diagnosis, reason="small oscillatory transient near stable symmetric equilibrium")

    index = (events.t >= rising[0]) & (events.t <= rising[-1])
    recent = Switches(events.t[index], events.side[index])
    settled = summarize_dominance(recent, rising[0], rising[-1])
    d = settled["durations"]
    sides = settled["duration_side"]
    if (sides == 1).sum() != options.min_cycles or (sides == 2).sum() != options.min_cycles:
        return dict(diagnosis, reason="extra or missing crossings within cycles")
    return dict(diagnosis, state="OSC", reason="settled periodic alternation", period=period,
                period_min=float(min(periods)), period_max=float(max(periods)),
                dominance_1=float(np.mean(d[sides == 1])), dominance_2=float(np.mean(d[sides == 2])),
                switch_rate=summary["count"] / summary["observation_time"],
                cycle_amplitude=float(np.mean(amplitudes)))
