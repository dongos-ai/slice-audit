"""Replay all four deterministic peak policies directly on archived correctness arrays."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import accumulate, pairwise
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.peak import audit_peaks
from scripts.peak_certificate import solve

POLICIES = ("complete", "eager", "commit", "lazy")


def exercise(names, bits, sizes, policy, order, batch, *, visits=None):
    """Use the ordinary scoring interface. Count actual model changes across calls."""
    switches = []
    billed = []
    prior = None
    scores = dict(zip(names, bits, strict=True))

    def choose(incumbent, decisions):
        switches.append(0)
        billed.append(0)
        return names[len(decisions) + 1]

    def score(name, ids):
        nonlocal prior
        if prior is not None and name != prior:
            switches[-1] += 1
        if visits is not None and name != prior:
            visits.append(name)
        prior = name
        billed[-1] += len(ids)
        return scores[name][ids]

    records = audit_peaks(
        sizes, names[0], len(names)-1, choose, score,
        policy=policy, task_order=order, batch=batch,
    )
    results = []
    expected = names[0]
    for i, (r, changes, charge) in enumerate(zip(records, switches, billed, strict=True),1):
        if r.decision=="ship":
            expected = names[i]
        if r.paid != charge or r.challenger != names[i] or r.next_incumbent != expected:
            raise ArithmeticError("incorrect promotion or scoring ledger")
        results.append(dict(
            decision=r.decision, failed_task=r.failed_task, paid=charge,
            depths=r.depths, switches=changes,
        ))
    return results


def study(job):
    path, out = job
    with np.load(path, allow_pickle=False) as f:
        steps = list(map(int, f["steps"]))
        bits = f["hits"]
        sizes = tuple(map(int,f["sizes"]))
    if bits.dtype != np.bool_ or bits.shape != (len(steps),sum(sizes)):
        raise ValueError("invalid trajectory")
    names = list(map(str,steps))
    primary = tuple(sorted(range(len(sizes)), key=sizes.__getitem__))
    configs = (("main", primary,64),("reverse",primary[::-1],64),("single",primary,1))
    audits = {}
    for label, order, batch in configs:
        audits[label] = {p:exercise(names,bits,sizes,p,order,batch) for p in POLICIES}

    cuts = list(accumulate(sizes,initial=0))
    counts = [[int(row[a:b].sum()) for a,b in pairwise(cuts)] for row in bits]
    receipt = solve(sizes,counts)
    local = [0]
    for i in range(1,len(steps)):
        if all(counts[i][t]+3*n//100>=counts[local[-1]][t] for t,n in enumerate(sizes)):
            local.append(i)
    obj = dict(run=path.stem, steps=steps, local=local, receipt=receipt, audits=audits)
    encoded = json.dumps(obj, separators=(",",":"),sort_keys=True).encode("ascii")
    dest = out/(path.stem+".json.gz")
    # No timestamp or source path in the gzip header.
    with dest.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
        f.write(encoded)
    return path.stem, receipt["paid"], [sum(row["paid"] for row in audits["main"][p]) for p in POLICIES]


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("inputs",type=Path)
    arg.add_argument("out",type=Path)
    arg.add_argument("--workers",type=int,default=2,choices=range(1,5))
    args = arg.parse_args()
    jobs = [(p,args.out) for p in sorted(args.inputs.glob("*.npz"))]
    if not jobs:
        arg.error("no correctness archives")
    args.out.mkdir(exist_ok=True,parents=True)
    print("Panel",args.inputs.name,len(jobs), "runs",flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, minimum, bills in pool.map(study, jobs):
            print(name,minimum,*bills,flush=True)


if __name__ == "__main__":
    main()
