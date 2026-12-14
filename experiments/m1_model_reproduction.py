"""M1 复现 Curtu 等的五组轨迹和 Shpiro 等图 5B 的周期曲线。"""

import argparse
import csv
import json
import platform
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

import numpy as np
import scipy

from rivalry.dominance import detect_switches
from rivalry.io import output_file, write_csv, write_json
from rivalry.models.adaptation import Parameters, hopf_reference, rates, simulate, symmetric_equilibrium
from .common import ROOT, results_dir
from .simulation import STATE_COLUMNS, evaluate, make_job, run_point


SWAP = [1, 0, 3, 2]
EXPECTED_STATES = {
    0.41: ["SIM_LOW", "OSC", "SIM_HIGH"],
    0.9: ["SIM_LOW", "OSC", "SIM_HIGH"],
    1.1: ["SIM_LOW", "OSC", "WTA", "OSC", "SIM_HIGH"],
}


def run_smoke(config, output):
    """核对方程对称性、五种代表状态和交换初态后的获胜方。"""
    p = Parameters(1.1, **config["model"])
    y = np.array(config["initial_state"])
    inputs = np.array((0.47, 0.53))
    forward = simulate(p, inputs, y, 100)
    swapped = simulate(p, inputs[::-1], y[SWAP], 100)
    symmetric = simulate(p, (0.51, 0.51), (.6, .6, .4, .4), 100)
    q = symmetric_equilibrium(0.51, p)
    swap_error = float(np.max(np.abs(forward.state[:, SWAP] - swapped.state)))
    symmetric_error = float(np.max(np.abs(symmetric.state[:, SWAP] - symmetric.state)))
    residual = float(np.max(np.abs(rates(q, (.51, .51), p))))

    rows, traces = [], []
    for example in config["examples"]:
        job = make_job(config, "example", 1.1, example["i"])
        row, trajectory = run_point(job, keep_trajectory=True)
        row["expected"] = example["state"]
        row["curtu_panel"] = example["panel"]
        if row["state"] == "OSC":
            half = row["period"] / 2
            last = trajectory.t[-1]
            times = np.linspace(last - 3 * half, last - half, 201)
            row["half_cycle_swap_error"] = float(np.max(
                np.abs(trajectory.dense(times)[SWAP] - trajectory.dense(times + half))))
            row["period_minus_two_episodes"] = abs(row["period"] - row["dominance_1"] - row["dominance_2"])
        rows.append(row)
        traces.append((example, row, trajectory))

    alt = np.asarray(config["alternate_initial_state"])
    for suite, initial in [("mirrored", y[SWAP]), ("alternate", alt), ("alternate_mirrored", alt[SWAP])]:
        rows.append(run_point(make_job(config, suite, 1.1, 1.0, initial)))

    results = {
        "input_and_population_swap_error": swap_error,
        "symmetric_trajectory_error": symmetric_error, "symmetric_equilibrium_residual": residual,
        "example_labels_match": all(r["state"] == r["expected"] for r in rows[:5]),
        "winner_pairs_match": all(r["state"] == "WTA" for r in (rows[2], *rows[5:])) and
                              rows[2].get("winner") != rows[5].get("winner") and
                              rows[6].get("winner") != rows[7].get("winner"),
        "episode_and_cycle_match": all(r["period_minus_two_episodes"] < 1e-4 and r["half_cycle_swap_error"] < 1e-3
                                       for r in rows if r.get("state") == "OSC"),
        "state_domain_ok": max(r.get("domain_error", 1) for r in rows) <= 1e-8,
    }
    results["pass"] = (max(swap_error, symmetric_error, residual) < 1e-8 and
                       all(v for v in results.values() if isinstance(v, bool)))
    write_csv(output / "data" / "examples.csv", rows)
    write_json(output / "smoke_checks.json", results)
    write_example_trajectories(output, traces)
    print(f"Five example states: {[r['state'] for r in rows[:5]]}; pass={results['pass']}", flush=True)
    return traces, results["pass"]


def write_example_trajectories(output, traces):
    with output_file(output / "data" / "example_trajectories.csv") as stream:
        writer = csv.writer(stream)
        writer.writerow(["i1", "i2", "beta", "time", *STATE_COLUMNS])
        for example, row, trajectory in traces:
            drive = example["i"]
            writer.writerows((drive, drive, row["beta"], time, *values)
                             for time, values in zip(trajectory.t, trajectory.state))
    event_rows = []
    for example, row, trace in traces:
        if row["state"] != "OSC":
            continue
        events = detect_switches(trace.t, trace.u, trace.dense)
        event_rows.extend({"i": example["i"], "time": time, "new_side": side}
                          for time, side in zip(events.t, events.side) if time >= row["analysis_start"])
    if event_rows:
        write_csv(output / "data" / "example_switches.csv", event_rows)


def sample_grid(bounds):
    if len(bounds) != 3 or not all(type(value) is int for value in bounds):
        raise ValueError("扫描范围需依次填写起点、终点和步距，均以千分之一为单位填整数。")
    first, last, increment = bounds
    if first > last or increment <= 0:
        raise ValueError("扫描起点不能超过终点，步距必须为正。")
    return range(first, last + 1, increment)


def boundary_jobs(config, base):
    jobs = []
    for beta in config["slice_beta"]:
        points = sorted((r for r in base if r["beta"] == beta), key=lambda r: r["i1"])
        if beta == 0.41:  # 弱互抑区另按 weak_milli 扫描。
            continue
        indices = set()
        for left, right in zip(points[:-1], points[1:]):
            if left["state"] != right["state"] or "UNRESOLVED" in (left["state"], right["state"]):
                indices.update(range(round(left["i1"] * 1000) + 1, round(right["i1"] * 1000)))
        jobs.extend(make_job(config, "boundary", beta, i / 1000) for i in sorted(indices))
    return jobs


def continuation_jobs(config, sweep):
    jobs = []
    for beta in config["slice_beta"]:
        points = sorted((r for r in sweep if r["beta"] == beta), key=lambda r: r["i1"])
        for index, row in enumerate(points):
            if row["state"] != "UNRESOLVED":
                continue
            for suite, neighbors in (("from_lower_input", reversed(points[:index])),
                                     ("from_higher_input", iter(points[index+1:]))):
                source = next((r for r in neighbors if r["state"] not in ("UNRESOLVED", "FAILED")), None)
                if source is None:
                    continue
                initial = np.array([source[f"final_{key}"] for key in STATE_COLUMNS])
                # 对称稳态用作初值时加微小差异，让两侧有机会分出优势。
                if source["state"].startswith("SIM"):
                    initial[:2] += (0.001, -0.001)
                initial = np.clip(initial, 0, 1)
                job = make_job(config, suite, beta, row["i1"], initial, tight=True)
                jobs.append((job, source["i1"]))
    return jobs


def figure_markers(config):
    # 用横纵坐标的刻度换算原图标记。图像像素的纵坐标向下增长。
    digitization = config["digitization"]
    c = digitization["calibration"]
    kx = 2 / (c["x2"] - c["x0"])
    ky = 600 / (c["y0"] - c["y600"])
    return [{"beta": m["beta"], "branch": m["branch"], "shape": m["shape"], "pixel_x": x, "pixel_y": y,
             "i": (x - c["x0"]) * kx, "figure_period": (c["y0"] - y) * ky,
             "delta_i": digitization["delta_pixels_x"] * kx, "delta_period": digitization["delta_pixels_y"] * ky}
            for m in digitization["markers"] for x, y in m["pixels"]]


def compare_markers(executor, config, output):
    markers = figure_markers(config)
    jobs = [make_job(config, "digitized", m["beta"], m["i"] + offset * m["delta_i"])
            for m in markers for offset in (0, -1, 1)]
    values = evaluate(executor, jobs, "Figure 5B anchors")
    for m, j in zip(markers, range(0, len(values), 3)):
        center, left, right = values[j:j + 3]
        m["state"] = center["state"]
        m["pass"] = False
        if all(r["state"] == "OSC" for r in (left, center, right)):
            slope = (right["period"] - left["period"]) / (2 * m["delta_i"])
            period = center["period"]
            ref = m["figure_period"]
            tolerance = max(.1 * ref, 2 * m["delta_period"] + abs(slope) * m["delta_i"])
            error = abs(period - ref)
            m.update(period=period, slope=slope, abs_error=error, rel_error=error / ref,
                     tolerance=tolerance, **{"pass": error <= tolerance})
    write_csv(output / "data" / "figure5b_comparison.csv", markers)
    return markers


def verify_precision(executor, config, output, sweep):
    pairs = [(float(beta), drive) for beta, drives in config["verify_i"].items() for drive in drives]
    # 改变步距后，部分核验点可能不在网格上。单独补算常规精度值，保持扫描表不变。
    lookup = {(r["beta"], r["i1"]): r for r in sweep}
    missing = [make_job(config, "precision_base", beta, drive)
               for beta, drive in pairs if (beta, drive) not in lookup]
    extra = evaluate(executor, missing, "Off-grid precision baselines") if missing else []
    lookup.update({(r["beta"], r["i1"]): r for r in extra})
    tight_jobs = [make_job(config, "tight", beta, drive, tight=True) for beta, drive in pairs]
    tight_rows = evaluate(executor, tight_jobs, "Tighter tolerances")
    mirrors = []
    for job in tight_jobs:
        mirror = 2 * job.params.theta + job.params.beta + job.params.g - job.drive
        mirrors.append(make_job(config, "input_mirror", job.params.beta, mirror,
                                1 - np.array(job.initial), tight=True))
    mirror_rows = evaluate(executor, mirrors, "Complementary trajectories")
    checks = []
    for key, t, m in zip(pairs, tight_rows, mirror_rows):
        base = lookup[key]
        check = {"beta": key[0], "i": key[1], "mirrored_i": m["i1"], "state": base["state"],
                 "tight_state": t["state"], "mirror_state": m["state"],
                 "same_state": base["state"] == t["state"],
                 "duration": base["duration"], "tight_duration": t["duration"], "mirror_duration": m["duration"]}
        if all(r["state"] == "OSC" for r in (base, t, m)):
            check.update(period=base["period"], tight_period=t["period"], mirror_period=m["period"],
                         rel_period_error=abs(t["period"] - base["period"]) / base["period"],
                         abs_period_error=abs(t["period"] - base["period"]),
                         mirror_rel_period_error=abs(m["period"] - t["period"]) / t["period"],
                         extrema_error=max(abs(t[k] - base[k]) for k in ("u1_min", "u1_max", "u2_min", "u2_max")))
        checks.append(check)
    write_csv(output / "data" / "precision_checks.csv", checks)
    write_csv(output / "data" / "precision_runs.csv", tight_rows + mirror_rows + extra)
    return checks


def run_sweep(config, output, workers):
    coarse = [make_job(config, "coarse", beta, i / 1000)
              for beta in config["slice_beta"] for i in sample_grid(config["coarse_milli"])]
    coarse_keys = {(j.params.beta, j.drive) for j in coarse}
    weak = [make_job(config, "weak_fine", .41, i / 1000)
            for i in sample_grid(config["weak_milli"]) if (.41, i / 1000) not in coarse_keys]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        base = evaluate(executor, coarse, "Coarse sweep")
        sweep = base + evaluate(executor, weak + boundary_jobs(config, base), "Refined sweep")
        sweep.sort(key=lambda r: (r["beta"], r["i1"]))
        write_csv(output / "data" / "sweep.csv", sweep)
        continuation = continuation_jobs(config, sweep)
        alternate = evaluate(executor, [j for j, _ in continuation], "Initial-condition probes")
        for r, (_, source) in zip(alternate, continuation):
            r["source_i"] = source
        if alternate:
            write_csv(output / "data" / "boundary_probes.csv", alternate)
        markers = compare_markers(executor, config, output)
        precision = verify_precision(executor, config, output, sweep)
    return sweep, alternate, markers, precision


def summarize_validation(sweep, probes, markers, precision, config):
    validation = {"slice_summary": [], "sweep_points": len(sweep)}
    topology_pass = True
    for beta, sliced in groupby(sweep, key=lambda row: row["beta"]):
        rows = list(sliced)
        counts = Counter(row["state"] for row in rows)
        resolved = [r for r in rows if r["state"] != "UNRESOLVED"]
        spans = []
        for state, run in groupby(resolved, key=lambda row: row["state"]):
            points = list(run)
            spans.append({"state": state, "min_i": points[0]["i1"], "max_i": points[-1]["i1"]})
        topology_pass &= [span["state"] for span in spans] == EXPECTED_STATES[beta]
        oscillations = [r for r in rows if r["state"] == "OSC"]
        if oscillations:
            peak = max(oscillations, key=lambda r: r["period"])
            center = 2 * config["model"]["theta"] + beta + config["model"]["g"]
            reference = hopf_reference(Parameters(beta, **config["model"]))
            branch_slopes = []
            for span in spans:
                if span["state"] == "OSC":
                    branch = [r for r in oscillations if span["min_i"] <= r["i1"] <= span["max_i"]]
                    branch_slopes.append(float(branch[-1]["period"] - branch[0]["period"]))
            if beta == 1.1:
                topology_pass &= len(branch_slopes) == 2 and branch_slopes[0] > 0 > branch_slopes[-1]
            else:
                topology_pass &= abs(peak["i1"] - center / 2) <= .01
        else:
            peak, reference = {}, None
            topology_pass = False
        validation["slice_summary"].append({"beta": beta, "counts": dict(counts), "observed_spans": spans,
            "peak_i": peak.get("i1"), "peak_period": peak.get("period"), "hopf_reference": reference,
            "unresolved_i": [r["i1"] for r in rows if r["state"] == "UNRESOLVED"]})

    weak = {r["i"]: r for r in precision if r["beta"] == .41 and "tight_period" in r}
    increases = [weak[high]["tight_period"] - weak[low]["tight_period"]
                 for low, high in ((.60, .62), (.62, .635), (.635, .655),
                                   (.71, .69), (.69, .675), (.675, .655)) if low in weak and high in weak]
    weak_error = max((r["abs_period_error"] for r in weak.values()), default=0)
    osc_checks = [r for r in precision if "rel_period_error" in r]
    mirror_states = {"SIM_LOW": "SIM_HIGH", "SIM_HIGH": "SIM_LOW", "SIM_MID": "SIM_MID",
                     "OSC": "OSC", "WTA": "WTA"}
    validation.update(topology_pass=bool(topology_pass), figure_anchors_passed=sum(m["pass"] for m in markers),
        figure_anchors_total=len(markers), boundary_probe_count=len(probes),
        weak_side_increments=increases, weak_period_numerical_error=weak_error,
        precision_labels_changed=[(r["beta"], r["i"]) for r in precision if not r["same_state"]],
        mirror_label_mismatches=[(r["beta"], r["i"]) for r in precision
                                 if r["tight_state"] in mirror_states
                                 and r["mirror_state"] != mirror_states[r["tight_state"]]],
        max_relative_period_change=max((r["rel_period_error"] for r in osc_checks), default=None),
        max_mirror_period_change=max((r["mirror_rel_period_error"] for r in osc_checks), default=None),
        max_activity_extrema_change=max((r["extrema_error"] for r in osc_checks), default=None))
    # 临界点的未决状态单独保留，精度比较只针对两次都判定出的状态。
    validation["precision_interior_pass"] = (bool(osc_checks) and
        validation["max_relative_period_change"] <= .01 and validation["max_mirror_period_change"] <= .005 and
        validation["max_activity_extrema_change"] <= .005 and not validation["mirror_label_mismatches"]
        and all(r["same_state"] for r in precision
            if "UNRESOLVED" not in (r["state"], r["tight_state"])))
    validation["weak_nonmonotonic_pass"] = len(increases) == 6 and min(increases) > 5 * weak_error
    validation["pass"] = (validation["topology_pass"] and all(m["pass"] for m in markers) and
                          validation["weak_nonmonotonic_pass"] and validation["precision_interior_pass"])
    return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "all"), default="all",
                        help="smoke 运行五组初检，all 还会扫描输入与互抑强度（默认 all）。")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "m1.json")
    parser.add_argument("--out", type=Path, default=results_dir("m1"),
                        help="输出目录，含 data/ 数据表、figures/ 图片和 JSON 验收记录。")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.stage == "all":
        for key in ("coarse_milli", "weak_milli"):
            try:
                sample_grid(config[key])
            except (TypeError, ValueError) as error:
                parser.error(f"{key} {error}")
        if sorted(config["slice_beta"]) != sorted(EXPECTED_STATES):
            parser.error("图 5B 的验收需要 slice_beta 包含 0.41、0.90、1.10 三档互抑强度。")
    data_dir = args.out / "data"
    figures_dir = args.out / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    from plotting.m1 import plot_examples, plot_sweep
    import matplotlib

    write_json(args.out / "run_metadata.json", {"stage": args.stage, "workers": args.workers,
               "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
               "matplotlib": matplotlib.__version__, "config": config})
    _, passed = run_smoke(config, args.out)
    plot_examples(data_dir, figures_dir)
    if not passed:
        return 1
    if args.stage == "all":
        sweep, alternate, markers, precision = run_sweep(config, args.out, args.workers)
        plot_sweep(sweep, markers, config, figures_dir)
        validation = summarize_validation(sweep, alternate, markers, precision, config)
        write_json(args.out / "validation.json", validation)
        print(f"Full validation pass={validation['pass']}", flush=True)
        return 0 if validation["pass"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
