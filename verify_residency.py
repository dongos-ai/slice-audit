"""Independently verify the demand-paging frontier on fixed model visits."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import verify_peaks as p
from scripts.peak_replay import replay
from scripts.resident_bound import minimum, warm_slots
from verify_peaks import require
from verify_record import derive

PANELS = {
    "development": ("decision_inputs", p.v.MIXTURES),
    "additional": ("peak_inputs", p.NEW_MIXES),
}
POLICIES = ("lru", "opt")


def lru(visits, limit):
    """An LRU miss follows at least k distinct intervening accesses."""
    previous = {}
    increments = [0] * (limit + 1)
    for i, m in enumerate(visits):
        if m not in previous:
            depth = limit
        else:
            depth = len(set(visits[previous[m]+1:i]))
        previous[m] = i
        increments[0] += 1
        increments[depth] -= 1
    values = []
    for k in range(limit):
        values.append(increments[k] + (values[-1] if values else 0))
    return values


def verify_trace(receipt, visits, limit):
    distinct = len(set(visits))
    require(0 < distinct <= limit, "trace cardinality")
    optimal = [minimum(visits, k) for k in range(1,limit+1)]
    online = lru(visits, limit)
    expected = dict(visits=visits, opt=optimal, lru=online)
    require(p.plain(receipt) == p.plain(expected), "requests or load counts disagree")
    require(online[0] == optimal[0] == len(visits), "one-slot identity")
    require(online[-1] == optimal[-1] == distinct and
            optimal.index(distinct) + 1 == warm_slots(visits), "lifetimes")
    require(all(a<=b for a,b in zip(optimal, online, strict=True)), "offline optimum")
    return dict(
        models=distinct, switches=len(visits)-1,
        warm=warm_slots(visits), lru_warm=online.index(distinct)+1,
        opt=optimal, lru=online,
    )


def audit_run(root, panel, run, receipt, limit):
    name, _, _, steps, hits, _ = run
    require(set(receipt) == {"record", "lazy"}, "policy set")
    visits = []
    lazy = replay(p.SIZES, hits, "lazy", p.ORDER, 64, visits=visits)
    one = derive(p.SIZES, hits, p.ORDER, 64)["record"]
    require([r["failed_task"] for r in lazy] == [r["failed_task"] for r in one],
            "changed first rejection")
    result = dict(run=name)
    for method, folder, rows in (("lazy","peaks",lazy),("record","record",one)):
        stored = p.read(root/folder/panel/(name+".json.gz"))
        require(stored["run"] == name and p.plain(steps) == p.plain(stored["steps"]) and
                p.plain(stored["audits"]["main"][method]) == p.plain(rows), "reference offer drift")
        if method == "record":
            visits = [0] + [i for i,r in enumerate(one,1) if sum(r["depths"][-1])]
        bill = verify_trace(receipt[method], visits, limit)
        bill["paid"] = sum(row["paid"] for row in rows)
        require(bill["switches"] == sum(row["switches"] for row in rows), "switch totals")
        require(bill["models"] == len(hits), "unqueried model on observed path")
        result[method] = bill
    return result


def pooled(runs, limit):
    def total(m,k):
        return sum(r[m][k] for r in runs)
    answers = total("record","paid") - total("lazy","paid")
    switches = total("lazy","switches") - total("record","switches")
    require(answers>0 and switches>0, "unexpected measured direction")
    extra = {}
    frontier = {}
    for policy in POLICIES:
        extra[policy] = [
            sum(r["lazy"][policy][k]-r["record"][policy][k] for r in runs)
            for k in range(limit)
        ]
        require(extra[policy][0] == switches and extra[policy][-1] == 0, "load endpoints")
        frontier[policy] = [
            dict(
                switch=s, load=w,
                slots=next((i for i,x in enumerate(extra[policy],1)
                            if s*switches + w*x < answers),None),
                ties=[i for i,x in enumerate(extra[policy],1) if s*switches+w*x==answers],
            ) for s in (0,1,2) for w in (1,10,100,1000)
        ]
    return dict(
        answers=answers, switches=switches, tie=str(Fraction(answers,switches)),
        first_loads=total("record","models"), record=total("record","paid"),
        lazy=total("lazy","paid"), extra=extra, frontier=frontier, runs=runs,
    )


def verify(root=p.v.ROOT, *, packet=None):
    data = p.read(packet or root/"record"/"residency.json.gz")
    require(set(data) == set(PANELS), "panels")
    groups = {panel: list(p.panel_runs(root/folder,mixes)) for panel,(folder,mixes) in PANELS.items()}
    limit = max(len(r[3]) for runs in groups.values() for r in runs)
    results = {}
    for panel, runs in groups.items():
        require(set(data[panel]) == {row[0] for row in runs}, "changed workload")
        measured = [audit_run(root,panel,r,data[panel][r[0]],limit) for r in runs]
        results[panel] = pooled(measured,limit)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,nargs="?",default=p.v.ROOT)
    parser.add_argument("--packet",type=Path)
    parser.add_argument("--json",action="store_true")
    args = parser.parse_args()
    report = verify(args.root,packet=args.packet)
    if args.json:
        print(json.dumps(report,allow_nan=False,indent=2))
    else:
        for name, row in report.items():
            print(name, len(row["runs"]), "runs. Saved answers", row["answers"],
                  "extra switches",row["switches"])
            for key, counts in row["extra"].items():
                print(key,"excess loads through first zero",counts[:counts.index(0)+1])
