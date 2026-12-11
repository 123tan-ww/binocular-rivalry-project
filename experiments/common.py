"""Paths and numeric output shared by the follow-up experiments."""

import csv
import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import matplotlib

from run_m1 import write_csv, write_json

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = (0.6, 0.4, 0.5, 0.5)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def settings():
    return json.loads((ROOT / "configs" / "m1.json").read_text(encoding="utf-8"))


def options(module, *, parallel=False):
    parser = ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results" / module,
                        help=f"Output directory (default: results/{module}/). "
                             "Upstream inputs are read from their usual project paths.")
    if parallel:
        parser.add_argument("--workers", type=int, default=4,
                            help="Number of worker processes (default: 4).")
    args = parser.parse_args()
    if parallel and args.workers < 1:
        parser.error("--workers must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def state_counts(rows):
    return dict(Counter(row["state"] for row in rows))
