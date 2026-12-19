"""Fail on any unexpected scientific result. Report host/timing differences separately."""

import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import numpy as np

PRIMARY = (
    "updates.csv",
    "locales.csv",
    "summary.json",
    "examples.json",
    "trials.csv.gz",
    "risk_checks.csv",
    "misses.json",
    "witness.csv",
    "witness.json",
    "figure.svg",
)
SENSITIVITY = ("parents.csv", "parents_updates.csv")
TRAIN = (
    "pilot.csv",
    "labels.json",
    "losses.csv",
    "transfer.csv",
    "transfer.json",
    "parents_training.csv",
)


def canonical(path):
    if path.suffix == ".gz":
        raw = gzip.decompress(path.read_bytes())
    else:
        raw = path.read_bytes()
    return raw.replace(b"\r\n", b"\n")


def verify(a, b, profile="full"):
    checks = list(PRIMARY)
    if profile != "primary":
        checks += list(SENSITIVITY)
    if profile == "full":
        checks += list(TRAIN)
    for name in checks:
        x, y = canonical(a / name), canonical(b / name)
        if x != y:
            raise AssertionError(
                f"{name} changed. Inspect the rerun and do not reuse the original claim."
            )
        print(f"{name:<26} {hashlib.sha256(y).hexdigest()}")
    if profile == "full":
        for name in ("panel.npz", "parents.npz"):
            with (
                np.load(a / name, allow_pickle=False) as x,
                np.load(b / name, allow_pickle=False) as y,
            ):
                if set(x.files) != set(y.files):
                    raise AssertionError(f"{name} schema changed")
                for k in x.files:
                    original, rerun = x[k], y[k]
                    if original.dtype != rerun.dtype or not np.array_equal(original, rerun):
                        raise AssertionError(f"changed predictions, labels or risks: {name} {k}")
                print(name, "identical arrays", len(x.files))

        def design(path):
            with path.open(newline="", encoding="utf8") as f:
                return [
                    {k: v for k, v in row.items() if k not in ("training_s", "cached_eval_s")}
                    for row in csv.DictReader(f)
                ]

        if design(a / "training.csv") != design(b / "training.csv"):
            raise AssertionError("training configurations changed")
    print(f"Reproduced {len(checks)} tables and files, profile={profile}. Timings excluded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expected", type=Path)
    parser.add_argument("observed", type=Path)
    parser.add_argument("--profile", choices=["primary", "panels", "full"], default="full")
    args = parser.parse_args()
    verify(args.expected, args.observed, args.profile)
