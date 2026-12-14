"""M1、M2 和 M3 共用的等强输入仿真及无噪声状态判断。"""

from dataclasses import asdict, dataclass

from rivalry.dynamics import ClassificationOptions, classify_dynamics
from rivalry.integration import SolverOptions
from rivalry.models.adaptation import Parameters, simulate


MODEL = "Shpiro 2007 Adaptation-LC Eq. (4)"
STATE_COLUMNS = ("u1", "u2", "a1", "a2")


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
        # 临界点的周期可能很长。延长仿真时按相同比例去掉初期过渡段。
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


def evaluate(executor, jobs, label):
    print(f"{label}: {len(jobs)} jobs", flush=True)
    rows = []
    for row in executor.map(run_point, jobs):
        rows.append(row)
        if len(rows) % 100 == 0 or len(rows) == len(jobs):
            print(f"{label}: {len(rows)}/{len(jobs)}", flush=True)
    return rows
