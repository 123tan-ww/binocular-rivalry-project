"""Run and verify the deterministic M1 reproduction from a single configuration."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from rivalry.adaptation import Parameters, SolverOptions, hopf_reference, rates, simulate, symmetric_equilibrium
from rivalry.metrics import ClassificationOptions, classify_dynamics, detect_switches


ROOT = Path(__file__).resolve().parent
MODEL = "Shpiro 2007 Adaptation-LC Eq. (4)"
STATE_COLUMNS = ("u1", "u2", "a1", "a2")
SWAP = [1, 0, 3, 2]


@dataclass(frozen=True)
class Job:
    suite: str
    params: Parameters
    drive: float
    initial: tuple
    solver: SolverOptions
    classifier: ClassificationOptions
    durations: tuple
    analysis_tau: float


def make_job(config, suite, beta, drive, initial=None, tight=False):
    return Job(suite, Parameters(beta, **config["model"]), drive,
               tuple(config["initial_state"] if initial is None else initial),
               SolverOptions(**config["tight_solver" if tight else "solver"]),
               ClassificationOptions(**config["classification"]), tuple(config["duration_tau"]),
               config["analysis_tau"])


def run_point(job, keep_trajectory=False):
    inputs = (job.drive, job.drive)
    evaluations = 0
    extension_reasons = []
    for duration_tau in job.durations:
        duration = duration_tau * job.params.tau_a
        # Preserve the burn-in fraction while allowing six cycles near a long-period boundary.
        observation_tau = job.analysis_tau * duration_tau / job.durations[0]
        start = (duration_tau - observation_tau) * job.params.tau_a
        trajectory = simulate(job.params, inputs, job.initial, duration, job.solver)
        result = classify_dynamics(trajectory, job.params, inputs, start, job.classifier)
        evaluations += trajectory.evaluations
        if result["state"] != "UNRESOLVED":
            break
        if duration_tau != job.durations[-1]:
            extension_reasons.append(result["reason"])

    row = {
        "suite": job.suite, "model": MODEL, "i1": job.drive, "i2": job.drive,
        **asdict(job.params), "time_unit": "model unit", "solver": "DOP853",
        **asdict(job.solver), "duration": float(trajectory.t[-1]), "analysis_start": start,
        "evaluations": evaluations, "event_rule": "sign reversal of u1-u2",
        "extension_reasons": " | ".join(extension_reasons), "solver_message": trajectory.message,
        **{f"initial_{key}": float(val) for key, val in zip(STATE_COLUMNS, job.initial)},
        **{f"final_{key}": float(val) for key, val in zip(STATE_COLUMNS, trajectory.state[-1])},
        **result,
    }
    return (row, trajectory) if keep_trajectory else row


def write_csv(path, rows):
    columns = list(dict.fromkeys(col for row in rows for col in row))
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def run_smoke(config, output):
    """Independent equation invariants, five original examples and both WTA winners."""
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
    write_csv(output / "examples.csv", rows)
    write_json(output / "smoke_checks.json", results)
    write_example_trajectories(output, traces)
    print(f"Five example states: {[r['state'] for r in rows[:5]]}; pass={results['pass']}", flush=True)
    return traces, results["pass"]


def write_example_trajectories(output, traces):
    with (output / "example_trajectories.csv").open("w", encoding="utf-8", newline="") as stream:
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
        write_csv(output / "example_switches.csv", event_rows)


def evaluate(executor, jobs, label):
    print(f"{label}: {len(jobs)} jobs", flush=True)
    rows = []
    for row in executor.map(run_point, jobs):
        rows.append(row)
        if len(rows) % 100 == 0 or len(rows) == len(jobs):
            print(f"{label}: {len(rows)}/{len(jobs)}", flush=True)
    return rows


def sample_grid(bounds):
    first, last, increment = bounds
    return range(first, last + 1, increment)


def boundary_jobs(config, base):
    jobs = []
    for beta in config["slice_beta"]:
        points = sorted((r for r in base if r["beta"] == beta), key=lambda r: r["i1"])
        if beta == 0.41:  # The whole weak branch has already been sampled at 0.001.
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
                # A converged symmetric source has lost its antisymmetric component.
                if source["state"].startswith("SIM"):
                    initial[:2] += (0.001, -0.001)
                initial = np.clip(initial, 0, 1)
                job = make_job(config, suite, beta, row["i1"], initial, tight=True)
                jobs.append((job, source["i1"]))
    return jobs


def figure_markers(config):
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
    write_csv(output / "figure5b_comparison.csv", markers)
    return markers


def verify_precision(executor, config, output, sweep):
    pairs = [(float(beta), drive) for beta, drives in config["verify_i"].items() for drive in drives]
    tight_jobs = [make_job(config, "tight", beta, drive, tight=True) for beta, drive in pairs]
    tight_rows = evaluate(executor, tight_jobs, "Tighter tolerances")
    lookup = {(r["beta"], r["i1"]): r for r in sweep}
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
    write_csv(output / "precision_checks.csv", checks)
    write_csv(output / "precision_runs.csv", tight_rows + mirror_rows)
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
        write_csv(output / "sweep.csv", sweep)
        continuation = continuation_jobs(config, sweep)
        alternate = evaluate(executor, [j for j, _ in continuation], "Initial-condition probes")
        for r, (_, source) in zip(alternate, continuation):
            r["source_i"] = source
        if alternate:
            write_csv(output / "boundary_probes.csv", alternate)
        markers = compare_markers(executor, config, output)
        precision = verify_precision(executor, config, output, sweep)
    return sweep, alternate, markers, precision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "all"), default="all",
                        help="Run the five-condition check or the full sweep (default: all).")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "m1.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "m1",
                        help="Output directory (default: results/m1/).")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    from rivalry.m1_plots import plot_examples, plot_sweep, summarize_validation
    import matplotlib

    write_json(args.out / "run_metadata.json", {"stage": args.stage, "workers": args.workers,
               "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
               "matplotlib": matplotlib.__version__, "config": config})
    traces, passed = run_smoke(config, args.out)
    plot_examples(traces, args.out)
    if not passed:
        return 1
    if args.stage == "all":
        sweep, alternate, markers, precision = run_sweep(config, args.out, args.workers)
        plot_sweep(sweep, markers, config, args.out)
        validation = summarize_validation(sweep, alternate, markers, precision, config)
        write_json(args.out / "validation.json", validation)
        print(f"Full validation pass={validation['pass']}", flush=True)
        return 0 if validation["pass"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
