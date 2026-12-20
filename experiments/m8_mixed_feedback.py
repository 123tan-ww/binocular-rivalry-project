"""M8：两种慢反馈的共存、共同输入扫描和留出刺激检验。"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from math import log2

import numpy as np
from scipy.optimize import brentq

from rivalry.dominance import detect_switches
from rivalry.dynamics import classify_dynamics
from rivalry.integration import SolverOptions
from rivalry.io import write_csv, write_json
from rivalry.models import mixed
from .common import options
from .m8_grid import CASES, DRIVES, INITIAL, TARGET, calibration_scan, landscape
from .psychophysics import WITHDRAWAL_FRACTIONS, TIGHT_SOLVER, human_reference
from .stimulus_withdrawal import remaining_time
from .unilateral_contrast import CONTRASTS, INPUT_STEPS


def params(name):
    g, gamma = CASES[name]
    return mixed.Parameters(g=g, gamma=gamma)


def evaluate(name, drive, varied=None, solver=TIGHT_SOLVER):
    inputs = (drive, drive if varied is None else varied)
    p = params(name)
    for duration in (7500, 15000, 30000):
        trajectory = mixed.simulate(p, inputs, INITIAL, duration, solver)
        row = classify_dynamics(trajectory, p, inputs, .4*duration, model=mixed)
        if row["state"] == "FAILED":
            raise RuntimeError(row)
        if row["state"] != "UNRESOLVED":
            break
    return dict(model=name, drive=drive, varied=inputs[1], g=p.g, gamma=p.gamma,
                duration=duration, state=row["state"], period=row.get("period"),
                dom_a=row.get("dominance_1"), dom_b=row.get("dominance_2"),
                winner=row.get("winner")), trajectory


def common_drive(name):
    row, trace = evaluate(name, DRIVES[1])
    records = []
    for t, state in zip(trace.t[-4801::8], trace.state[-4801::8]):
        u, v, a, b, d, e = state
        records.append(dict(model=name, time_s=(t-trace.t[-1]+1200)/100,
                            u=u, v=v, a=a, b=b, d=d, e=e))
    return row, records


def match(job):
    name, scan = job
    g, gamma = CASES[name]
    rows = [r for r in scan if r["g"] == g and r["gamma"] == gamma]
    brackets = [(a["drive"], b["drive"]) for a, b in zip(rows, rows[1:])
                if a["period"] and b["period"] and a["period"] >= TARGET >= b["period"]]
    if not brackets:
        raise RuntimeError(f"No descending branch near target for {name}")

    def error(i):
        row, _ = evaluate(name, i, solver=SolverOptions())
        if row["state"] != "OSC":
            raise RuntimeError(f"Not oscillatory: {row}")
        return row["period"]-TARGET

    left, right = brackets[-1]
    drive = brentq(error, left, right, xtol=1e-10)
    row, _ = evaluate(name, drive)
    if row["state"] != "OSC" or abs(row["period"]-TARGET) > .01:
        raise RuntimeError(f"Baseline mismatch: {row}")
    return dict(**row, left=left, right=right)


def perturbed(job):
    name, drive, loss = job
    row, _ = evaluate(name, drive, drive*(1-loss))
    return name, loss, row


def withdrawn(job):
    name, drive, solver = job
    base, trace = evaluate(name, drive, solver=solver)
    if base["state"] != "OSC":
        raise RuntimeError(base)
    events = detect_switches(trace.t, trace.u, trace.dense)
    t = events.t[events.side == 1][-2]
    initial = trace.dense(t)
    rows = []
    for f in WITHDRAWAL_FRACTIONS:
        gap = f*TARGET/2
        status, s, restored = remaining_time(mixed, params(name), drive, initial, gap, 0, 5*TARGET, solver)
        rows.append(dict(model=name, fraction=f, drive=drive, gap_s=gap/100, status=status,
                         remaining_s=s/100 if s is not None else None,
                         predicted=s/base["dom_a"] if s is not None else None,
                         a_start=initial[2], d_start=initial[4],
                         a_restore=restored[2], d_restore=restored[4]))
    return rows


def score(rows):
    errors = [r["error_pp"] for r in rows if r["error_pp"] is not None]
    return dict(expected=len(rows), observed=len(errors),
                mae_pp=float(np.mean(errors)) if len(errors) == len(rows) else None)


def test_predictions(pool, matched):
    # 对比度每减半时，B 的输入按原始基线的固定比例降低。相同降幅只积分一次。
    losses = sorted({-step*log2(c) for step in INPUT_STEPS for c in CONTRASTS[1:]})
    jobs = [(b["model"], b["drive"], loss) for b in matched for loss in losses]
    cases = {(name, loss): row for name, loss, row in pool.map(perturbed, jobs)}
    reference = {(r["series"], r["level"]): r["normalized_duration"] for r in human_reference()}
    bias = []
    for base in matched:
        name = base["model"]
        for step in INPUT_STEPS:
            for c in CONTRASTS:
                row = cases[name, -step*log2(c)] if c < 1 else base
                for side, key in (("fixed", "dom_a"), ("varied", "dom_b")):
                    value = row[key]/base[key] if row["state"] == "OSC" else None
                    human = reference[side, c]
                    bias.append(dict(model=name, step=step, contrast=c, side=side, state=row["state"],
                                     drive=base["drive"], input_b=row["varied"], predicted=value, human=human,
                                     error_pp=None if value is None else 100*abs(value-human)))
    tasks = [(b["model"], b["drive"], solver) for b in matched for solver in (TIGHT_SOLVER, SolverOptions())]
    check = list(pool.map(withdrawn, tasks))
    gaps = []
    for accurate, standard in zip(check[::2], check[1::2]):
        for r, coarse in zip(accurate, standard, strict=True):
            if r["status"] != coarse["status"]:
                raise RuntimeError("Changing solver altered event status")
            human = reference["counterphase", r["fraction"]]
            v = r["predicted"]
            gaps.append(dict(**r, human=human, error_pp=None if v is None else 100*abs(v-human),
                             solver_diff_pp=None if v is None else 100*abs(v-coarse["predicted"])))
    summary = []
    for name in CASES:
        if name == "inhibition":
            continue
        for step in INPUT_STEPS:
            part = [r for r in bias if r["model"] == name and r["step"] == step and r["contrast"] < 1]
            # 三种模型都仍交替的相同刺激点，仅作为补充，不掩盖停止切换的条件。
            failed = {r["contrast"] for r in bias if r["step"] == step and r["predicted"] is None}
            shared = [r["error_pp"] for r in part if r["contrast"] not in failed]
            summary.append(dict(model=name, task="contrast", step=step, **score(part),
                                shared_n=len(shared), shared_mae_pp=float(np.mean(shared)) if shared else None))
        part = [r for r in gaps if r["model"] == name and r["fraction"] > 0]
        summary.append(dict(model=name, task="withdrawal", step=None, **score(part)))
    return bias, gaps, summary


def compute(out, workers):
    data = out/"data"
    data.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        grid = pool.submit(landscape)
        scan = pool.submit(calibration_scan)
        controls, traces = zip(*pool.map(common_drive, CASES))
        write_csv(data/"controls.csv", list(controls))
        write_csv(data/"traces.csv", [r for group in traces for r in group])
        print("Common inputs checked", flush=True)
        write_csv(data/"calibration.csv", scan.result())
        matched = list(pool.map(match, [(name, scan.result()) for name in list(CASES)[1:]]))
        write_csv(data/"matched.csv", matched)
        print("Equal drive baselines locked", flush=True)
        bias, gaps, summary = test_predictions(pool, matched)
        write_csv(data/"contrast.csv", bias)
        write_csv(data/"withdrawal.csv", gaps)
        write_csv(data/"summary.csv", summary)
        write_csv(data/"grid.csv", grid.result())
    write_json(out/"settings.json", dict(parameters={n: asdict(params(n)) for n in CASES},
               initial=INITIAL, seconds_per_unit=.01, target=TARGET, drives=DRIVES, grid_steps=[.4, .2],
               contrast_steps=INPUT_STEPS, gaps=WITHDRAWAL_FRACTIONS, solver=asdict(TIGHT_SOLVER),
               numpy=np.__version__))


def main():
    from plotting.m8 import redraw_figures
    args = options("m8", parallel=True)
    compute(args.out, args.workers)
    redraw_figures(args.out/"data", args.out/"figures")


if __name__ == "__main__":
    main()
