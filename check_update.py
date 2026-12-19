"""Audit one local CSV of reference and candidate predictions. No network or model weights."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import secrets

import numpy as np

from src.gate import audit, bucketize, full, witness_only


def check(rows, method="exact", seed=None, compare=False):
    """For a live model, replace ask() with the callback described in docs/USAGE.md."""
    labels = []
    old = []
    risk = []
    locales = []
    row_ids = set()
    rows = list(rows)
    for line, record in enumerate(rows, start=2):
        required = ("id", "group", "label", "reference", "candidate", "risk")
        if any(not (record.get(k) or "").strip() for k in required):
            raise ValueError(f"missing field on line {line}")
        key = (record["group"], record["id"])
        if key in row_ids:
            raise ValueError(f"duplicate group and id on line {line}")
        row_ids.add(key)
        labels.append(record["label"])
        old.append(record["reference"])
        locales.append(record["group"])
        risk.append(float(record["risk"]))
    if not np.isfinite(risk).all():
        raise ValueError("risk must be finite")
    if not labels:
        raise ValueError("no examples")
    correct = np.asarray(old) == np.asarray(labels)
    sets = bucketize(locales, correct)
    asked = []

    def ask(idx):
        asked.extend(int(i) for i in idx)
        return np.array([rows[i]["candidate"] != labels[i] for i in idx])

    if method == "exact":
        rec = witness_only(sets, risk, ask)
        seed = None
    elif method in ("focused", "uniform"):
        if seed is None:
            seed = secrets.randbits(64)
        options = {} if method == "focused" else {"prefix": 0, "extra": 0}
        rec = audit(sets, risk, ask, seed, detail=True, **options)
    else:
        raise ValueError("unknown method")
    if len(set(asked)) != rec.calls or len(asked) != rec.calls:
        raise ArithmeticError("duplicate query or bad counter")
    result = dict(
        method=method,
        seed=seed,
        eligible=int(correct.sum()),
        groups=[
            dict(group=name, size=len(idx), first_block=len(idx) // 20 + 1)
            for name, idx in zip(np.unique(locales).tolist(), sets)
        ],
        audit=asdict(rec),
    )
    if compare:
        # Optional validation of the fixed-suite decision is separate work.
        actual = full(sets, np.array([r["candidate"] != r["label"] for r in rows]))
        result["validation"] = dict(
            census=actual,
            agrees=actual == rec.outcome,
            extra_eligible_rows=int(correct.sum()) - rec.calls,
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--method", choices=["exact", "focused", "uniform"], default="exact")
    p.add_argument("--seed", type=int, help="set only to reproduce a past random audit")
    p.add_argument("--compare", action="store_true", help="also check the full eligible population")
    args = p.parse_args()
    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        print(json.dumps(check(csv.DictReader(f), args.method, args.seed, args.compare), indent=2))
