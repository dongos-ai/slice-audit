"""Recompute the descriptive follow-ups from prediction arrays. No model access."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gate import audit, bucketize, witness_only, full, BLOCK
from src.design import PROBE
from src.evaluate import archive, write_csv


def exact(h, out):
    good = h["truth"] == h["reference"]
    sets = bucketize(h["language"], good)
    rows = []
    for j, cls in enumerate(h["candidates"]):
        wrong = cls != h["truth"]
        truth = full(sets, wrong)
        visited = np.zeros(len(wrong), bool)

        def ask(i):
            if visited[i].any() or len(np.unique(i)) != len(i) or not good[i].all():
                raise ValueError("duplicate or ineligible request")
            visited[i] = True
            return wrong[i]

        rec = witness_only(sets, h["risk"], ask, batch=128)
        if rec.outcome != truth or rec.calls != visited.sum():
            raise ArithmeticError("witness-only audit disagrees with census")
        if truth == BLOCK:
            g = rec.group
            if (wrong[sets[g]] & visited[sets[g]]).sum() * 20 <= len(sets[g]):
                raise ArithmeticError("insufficient witness")
        elif rec.calls != good.sum():
            raise ArithmeticError("clear without census")
        rows.append(
            dict(candidate=j, truth=truth, calls=rec.calls, rounds=rec.rounds, group=rec.group)
        )
    write_csv(out / "witness.csv", rows)
    calls = np.array([r["calls"] for r in rows])
    bad = np.array([r["truth"] == BLOCK for r in rows])
    info = dict(
        eligible=int(good.sum()),
        mean_calls=float(calls.mean()),
        calls_ship=float(calls[~bad].mean()),
        calls_block=float(calls[bad].mean()),
        saved_fraction=float(1 - calls.mean() / good.sum()),
        candidate_20=rows[20],
        census_agreements=len(rows),
    )
    print(info, flush=True)
    (out / "witness.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


def sensitivity(h, panel, out):
    with np.load(panel, allow_pickle=False) as data:
        references, risks, candidates = [data[key] for key in ("reference", "risk", "candidates")]
    n = len(h["truth"])
    if references.shape != (4, n) or risks.shape != (4, n) or candidates.shape != (4, 64, n):
        raise ValueError("unexpected sensitivity panel shape")
    if not np.isfinite(risks).all() or any(
        x.min() < 0 or x.max() >= 60 for x in (references, candidates)
    ):
        raise ValueError("invalid sensitivity panel")
    detail = []
    summaries = []
    for p, (ref, risk, updates) in enumerate(zip(references, risks, candidates), start=1):
        good = h["truth"] == ref
        sets = bucketize(h["language"], good)
        costs = np.zeros((64, 2, 32), dtype=int)
        errors = np.zeros_like(costs, dtype=bool)
        blocked = np.zeros(64, dtype=bool)
        gains = np.zeros(64, dtype=bool)
        for j, variant in enumerate(updates):
            wrong = variant != h["truth"]
            true = full(sets, wrong)
            blocked[j] = true == BLOCK
            gains[j] = (~wrong).sum() > good.sum()
            for rep in range(32):
                key = 2_000_000 + 100_000 * p + 100 * j + rep
                for i, params in enumerate((PROBE, {"prefix": 0, "extra": 0})):
                    rec = audit(sets, risk, lambda ix: wrong[ix], key, **params)
                    costs[j, i, rep] = rec.calls
                    errors[j, i, rep] = rec.outcome != true
            detail.append(
                dict(
                    parent=p,
                    candidate=j,
                    truth=true,
                    accuracy=float((~wrong).mean()),
                    focused=float(costs[j, 0].mean()),
                    uniform=float(costs[j, 1].mean()),
                    focused_errors=int(errors[j, 0].sum()),
                    uniform_errors=int(errors[j, 1].sum()),
                )
            )
        diff = (costs[:, 1].mean(axis=1) - costs[:, 0].mean(axis=1)) / good.sum()
        info = dict(
            parent=p,
            eligible=int(good.sum()),
            reference_accuracy=float(good.mean()),
            blocked=int(blocked.sum()),
            higher_but_blocked=int((blocked & gains).sum()),
            focused=float(costs[:, 0].mean()),
            uniform=float(costs[:, 1].mean()),
            saved_fraction=float(diff.mean()),
            cheaper=int((diff > 0).sum()),
            failing_audits=32 * int(blocked.sum()),
            passing_audits=32 * int((~blocked).sum()),
            focused_misses=int(errors[blocked, 0].sum()),
            focused_false_blocks=int(errors[~blocked, 0].sum()),
            uniform_misses=int(errors[blocked, 1].sum()),
            uniform_false_blocks=int(errors[~blocked, 1].sum()),
        )
        summaries.append(info)
        print(info, flush=True)
    write_csv(out / "parents_updates.csv", detail)
    write_csv(out / "parents.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--panel", type=Path, default=None)
    parser.add_argument("--parents", type=Path, default=None)
    parser.add_argument("--witness-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    main = archive(args.panel or args.out / "panel.npz")
    exact(main, args.out)
    if not args.witness_only:
        sensitivity(main, args.parents or args.out / "parents.npz", args.out)
