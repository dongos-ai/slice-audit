"""Reproduce item-level charges in a chain of directly paired model audits."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.chain_inputs import MIXES
from scripts.datadecide import TASKS
from src.chain import audit_chain, replay_seed
from src.releases import target_sets
from verify_trajectories import SUITE, TASKS as LAYOUT, SCHEDULE

REPS = 32
METHODS = ("fresh", "shared")


def csv_rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write(out, rows):
    with out.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def inputs(root):
    seen = set()
    identity = set()
    names = []
    for mix in MIXES:
        manifest = csv_rows(root / (mix + ".csv"))
        if {(r["size"],int(r["seed"])) for r in manifest}!=set(SCHEDULE):
            raise ValueError("the observed model and training seed grid is incomplete")
        for r in manifest:
            file = f"{mix}-{r['size']}-{int(r['seed'])}.npz"
            if file in seen or r["file"] != file or r["mixture"] != mix:
                raise ValueError("duplicate or invalid filename")
            seen.add(file)
            path = root / file
            with np.load(path) as z:
                identity.add(str(z["identity"]))
                steps = z["steps"]
                # Integrity checks on this exact archive, not assumptions about
                # checkpoint frequency. The reducer keeps every available step.
                count,first,last=SCHEDULE[r["size"],int(r["seed"])]
                schedule=set(range(first,last,first))|{last}
                if len(schedule)!=count:
                    raise ValueError("unexpected default schedule")
                if file=="falcon-750M-2.npz":
                    schedule-={27500,48750}
                if file=="fineweb-pro-1B-5.npz":
                    schedule.add(62250)
                if (
                    r["identity"] != str(z["identity"])
                    or str(z["identity"]) != SUITE
                    or tuple(z["tasks"]) != TASKS
                    or tuple(z["sizes"]) != tuple(LAYOUT.values())
                    or len(steps) != int(r["steps"])
                    or steps.tolist()!=sorted(schedule)
                    or len(steps) < 2
                    or steps.dtype.kind not in "iu"
                    or steps[0] <= 0
                    or np.any(steps[:-1] >= steps[1:])
                    or steps[0] != int(r["first"])
                    or steps[-1] != int(r["last"])
                    or int(r["items"]) != 13598
                    or sum(z["sizes"]) != 13598
                    or z["hits"].shape != (len(steps), 13598)
                    or z["hits"].dtype.kind != "b"
                ):
                    raise ValueError("inconsistent manifest or array")
            names.append((path, mix, r["size"], r["seed"]))
    if len(identity) != 1 or {x.name for x in root.glob("*.npz")} != seen:
        raise ValueError("different suite or extra trajectories")
    return names


def one(args):
    (path, mix, size, train_seed), reps = args
    with np.load(path) as z:
        sizes = list(map(int, z["sizes"]))
        steps = list(map(str, z["steps"]))
        hits = dict(zip(steps, z["hits"], strict=True))
    n = sum(sizes)
    rowkey = dict(run=path.stem, mixture=mix, size=size, training_seed=train_seed)
    truth = {}
    for a, b in zip(steps, steps[1:]):
        rule = target_sets(sizes, hits[a])
        truth[b] = rule.vote(~hits[b])
    results = []
    for r in range(reps):
        for method in METHODS:
            shared = method == "shared"
            seeds = (
                [replay_seed(path.stem, r)]
                if shared
                else [replay_seed(path.stem, r, i) for i in range(len(steps) - 1)]
            )
            # Check actual charged IDs independently of the two-vector cache.
            # This diagnostic stores a full mask and never feeds it to the test.
            seen = {s: np.zeros(n, bool) for s in steps}

            def score(model, ids):
                if seen[model][ids].any():
                    raise ArithmeticError("duplicate purchase")
                seen[model][ids] = True
                return hits[model][ids]

            data = audit_chain(sizes, steps, score, shared=shared, seeds=seeds)
            if sum(int(z.sum()) for z in seen.values()) != sum(row.paid for row in data):
                raise ArithmeticError("charge reconciliation")
            for i, rec in enumerate(data):
                vote = rec.audit
                results.append(
                    dict(
                        **rowkey,
                        rep=r,
                        policy=method,
                        edge=i,
                        ref=rec.previous,
                        step=rec.candidate,
                        truth=truth[rec.candidate],
                        decision=vote.outcome,
                        group=vote.group,
                        reason=vote.reason,
                        rounds=vote.rounds,
                        reference=rec.reference_misses,
                        candidate=vote.calls,
                        paid=rec.paid,
                        reuse=rec.reused,
                        submissions=rec.submissions,
                        loads=rec.model_loads,
                        **dict(zip(TASKS, vote.depths, strict=True)),
                    )
                )
    print("chains", path.stem, len(steps) - 1, len(results), flush=True)
    return results


def run(inputs_folder, out, workers):
    jobs = [(item, REPS) for item in inputs(inputs_folder)]
    out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for batch in pool.map(one, jobs) for r in batch]
    write(out / "decisions.csv", rows)
    print(json.dumps({"runs": len(jobs), "records": len(rows)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    a = p.parse_args()
    run(a.inputs, a.out, a.workers)
