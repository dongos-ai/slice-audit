"""Exploratory one-resident-model costs, checked against actual scorer calls."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.chains import TASKS, csv_rows, write
from src.chain import audit_chain, replay_seed
from verify_trajectories import TASKS as WIDTHS


def schedule(prev, depths, sizes, window):
    """Return reference misses, model loads and paid but unused answers."""
    p = np.zeros(len(sizes), dtype=np.int64) if prev is None else np.asarray(prev)
    d = np.asarray(depths)
    end = np.minimum(sizes, ((d + window - 1) // window) * window)
    missed = int(np.maximum(0, end - p).sum())
    waste = int(np.maximum(0, end - np.maximum(d, p)).sum())
    loads = 2 if prev is None else 1
    # A window only swaps back to the reference if some still-active task
    # requires previously unscored items. The candidate is always visited.
    for start in range(window, int(max(d)), window):
        if np.any((d > start) & (p < np.minimum(sizes, start + window))):
            loads += 2
    return missed, loads, waste


def live_check(src, run, records, charges):
    """Replay the first replication for every run with actual 8-batch lookahead."""
    with np.load(src / (run + ".npz")) as z:
        sizes = z["sizes"].tolist()
        names = list(map(str, z["steps"]))
        data = dict(zip(names, z["hits"], strict=True))
    models = []
    calls = 0

    def score(model, ids):
        nonlocal calls
        calls += len(ids)
        if not models or model != models[-1]:
            models.append(model)
        return data[model][ids]

    replay = audit_chain(
        sizes, names, score, shared=True, seeds=[replay_seed(run, 0)], lookahead_batches=8
    )
    for line, rec, (paid, loads, unused) in zip(records, replay, charges, strict=True):
        if (
            (rec.paid, rec.model_loads, rec.unused_reference) != (paid, loads, unused)
            or rec.audit.depths != tuple(int(line[k]) for k in TASKS)
            or rec.audit.outcome != line["decision"]
            or rec.audit.reason != line["reason"]
            or rec.audit.group != int(line["group"])
        ):
            raise ArithmeticError("prefetch changed the test or its cost")
    if calls != sum(x[0] for x in charges) or len(models) != sum(x[1] for x in charges):
        raise ArithmeticError("incorrect number of physical calls or loads")


def run(src, out):
    groups = defaultdict(list)
    for r in csv_rows(out / "decisions.csv"):
        if r["policy"] == "shared":
            groups[r["run"], int(r["rep"])].append(r)
    sizes = np.array(list(WIDTHS.values()), np.int64)
    totals = []
    for (name, rep), rows in sorted(groups.items()):
        rows.sort(key=lambda x: int(x["edge"]))
        depths = np.array([[int(r[k]) for k in TASKS] for r in rows], np.int64)
        num = len(rows) + 1
        totals.append(
            dict(run=name, rep=rep, window=0, paid=num * sum(WIDTHS.values()), loads=num, unused=0)
        )
        for window in (64, 128, 256, 512, 1024, 2048, 4096):
            items = []
            for i, d in enumerate(depths):
                ref, loads, waste = schedule(None if not i else depths[i - 1], d, sizes, window)
                items.append((ref + int(d.sum()), loads, waste))
                if window == 64 and (
                    ref != int(rows[i]["reference"]) or loads != int(rows[i]["loads"]) or waste
                ):
                    raise ArithmeticError("incorrect on-demand replay")
            if window == 512 and rep == 0:
                live_check(src, name, rows, items)
            totals.append(
                dict(
                    run=name,
                    rep=rep,
                    window=window,
                    paid=sum(a for a, _, _ in items),
                    loads=sum(b for _, b, _ in items),
                    unused=sum(c for _, _, c in items),
                )
            )
    write(out / "windows.csv", totals)
    results = []
    for w in sorted({r["window"] for r in totals}):
        data = [r for r in totals if r["window"] == w]
        row = dict(window=w, **{k: sum(r[k] for r in data) for k in ("paid", "loads", "unused")})
        if not w:
            census = row
        for e in (0, 100, 250, 500, 1000, 2000):
            row[f"saving_{e}"] = 1 - (row["paid"] + row["loads"] * e) / (
                census["paid"] + census["loads"] * e
            )
        extra = row["loads"] - census["loads"]
        row["breakeven"] = (census["paid"] - row["paid"]) / extra if extra else ""
        results.append(row)
    write(out / "capacity.csv", results)
    print("Reconciled", len(groups), "schedules and directly executed one 512-row replay per run.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.source, a.out)
