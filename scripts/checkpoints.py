"""Replay complete checkpoint trajectories without any language-model dependencies."""

import argparse
import csv
import gzip
import io
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import zlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.releases import POLICIES, edges, target_sets

MIXES = ("dclm-baseline", "dolma1.7", "fineweb-edu")
REPS = 32


def table(out, rows):
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def trial_seed(name, i, j, r):
    return zlib.crc32(f"615005/{name}/{i}/{j}/{r}".encode())


def trajectory(task):
    p, out, reps = task
    with np.load(p) as z:
        hits, sizes, steps, names = [z[k] for k in ("hits", "sizes", "steps", "tasks")]
    if hits.dtype.kind != "b" or hits.shape != (len(steps), sum(sizes)):
        raise ValueError("trajectory layout")
    starts = np.r_[0, sizes.cumsum()[:-1]]
    details = []
    result = []
    trace = io.StringIO()
    wr = csv.writer(trace, lineterminator="\n")
    wr.writerow(
        ("mode", "ref", "step", "seed", "method", "calls", "rounds", "outcome", "reason", "task")
    )
    for mode in ("next", "anchor"):
        pairs = list(edges(steps, mode))
        for pos, (i, j) in enumerate(pairs):
            ref = hits[i]
            new = hits[j]
            wrong = ~new
            rule = target_sets(sizes, ref)
            if len(rule.groups) != len(sizes):
                raise ValueError("inactive task")
            truth = rule.vote(wrong)
            gross = "ship"
            net = "ship"
            key = dict(run=p.stem, mode=mode, ref=int(steps[i]), step=int(steps[j]))
            for t, start, n in zip(names, starts, sizes, strict=True):
                a, b = ref[start : start + n], new[start : start + n]
                lost = int((a & ~b).sum())
                won = int((~a & b).sum())
                if lost > int(a.sum()) // 20:
                    gross = "block"
                if lost - won > 3 * int(n) // 100:
                    net = "block"
                details.append(
                    dict(**key, task=t, n=int(n), correct=int(a.sum()), lost=lost, recovered=won)
                )
            if net != truth:
                raise ArithmeticError("inconsistent decisions")
            meta = dict(
                **key,
                n=len(ref),
                late=int(2 * pos >= len(pairs)),
                old=int(ref.sum()),
                new=int(new.sum()),
                truth=truth,
                retention=gross,
            )
            for policy in POLICIES:
                calls = []
                errors = rounds = 0
                for r in range(reps):
                    seed = trial_seed(p.stem, i, j, r)
                    rec = rule.run(policy, wrong.__getitem__, seed)
                    errors += int(rec.outcome != truth)
                    rounds += rec.rounds
                    calls.append(rec.calls)
                    wr.writerow(
                        (
                            mode,
                            int(steps[i]),
                            int(steps[j]),
                            seed,
                            policy,
                            rec.calls,
                            rec.rounds,
                            rec.outcome,
                            rec.reason,
                            rec.group,
                        )
                    )
                result.append(
                    dict(
                        **meta,
                        method=policy,
                        trials=reps,
                        errors=errors,
                        calls=sum(calls),
                        rounds=rounds,
                        p95=int(np.quantile(calls, 0.95, method="higher")),
                    )
                )
    with (out / (p.stem + ".csv.gz")).open("wb") as stream:
        with gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0, compresslevel=6) as f:
            f.write(trace.getvalue().encode())
    print(p.stem, len(steps), len(result), flush=True)
    return result, details


def run(src, out, reps, workers):
    files = []
    identities = set()
    out.mkdir(parents=True, exist_ok=True)
    for mix in MIXES:
        with (src / (mix + ".csv")).open() as f:
            for r in csv.DictReader(f):
                p = src / r["file"]
                if p.name != f"{mix}-{r['size']}-{r['seed']}.npz" or p.parent != src:
                    raise ValueError("untrusted trajectory name")
                with np.load(p) as z:
                    identities.add(str(z["identity"]))
                    if str(z["identity"]) != r["identity"] or len(z["steps"]) != int(r["steps"]):
                        raise ValueError("input mismatch")
                files.append(p)
    if len(identities) != 1 or len(files) != len(set(files)):
        raise ValueError("suites not aligned")
    tasks = [(p, out, reps) for p in files]
    with ProcessPoolExecutor(workers) as pool:
        pairs = list(pool.map(trajectory, tasks))
    for j, name in enumerate(("edges", "outcomes")):
        table(out / (name + ".csv"), [r for pair in pairs for r in pair[j]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reps", type=int, choices=range(1, REPS + 1), default=REPS)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    a = p.parse_args()
    run(a.source, a.out, a.reps, a.workers)
