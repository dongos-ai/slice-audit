"""Certify the high-water mark decisions, exact minimum receipts and charge histories.

Every check independently replays the four main policies from Boolean arrays
and compares verdicts, prefix depths, bills and model switch counts per offer.
Use --exact to extend that replay to the reverse-order and single-item runs.
--json retains each trajectory, including its missing and extra checkpoints
relative to the nominal training cadence.
"""

import argparse
import csv
import gzip
from itertools import accumulate, pairwise
import json
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

import verify_decisions as v
from verify_trajectories import require, unique_fields
from scripts.peak_bound import check
from scripts.peak_replay import replay

NEW_MIXES = ("dclm-baseline-25p-dolma1.7-75p","dolma1.7-no-math-no-code","falcon-with-cc-top-20p")
POLICIES = ("complete","eager","commit","lazy")
METRICS = ("paid", "switches", "partial", "revisit_offers", "reference_paid")
SIZES = v.SIZES
ORDER = tuple(sorted(range(len(SIZES)),key=SIZES.__getitem__))
# Main and reversed task schedules use 64-item batches. Single changes only the batch.
CONFIGS = {"main":(ORDER,64), "reverse":(ORDER[::-1],64), "single":(ORDER,1)}


def read(path):
    with gzip.open(path,"rb") as f:
        raw = f.read(4_000_001)
    require(len(raw)<=4_000_000, "oversized result")
    return json.loads(raw,object_pairs_hook=unique_fields)


def plain(value):
    """Require canonical JSON types, distinguishing booleans from integer indices."""
    return json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False)


def truth(counts):
    peak = list(counts[0])
    result = [0]
    for i,row in enumerate(counts[1:],1):
        if all(100*(p-x)<=3*n for p,x,n in zip(peak,row,SIZES,strict=True)):
            result.append(i)
            peak = list(map(max,peak,row))
    return result


def compare_rows(label, hits, sizes, accepted, records, order, batch, policy, exact):
    """Check each verdict before any later purchases.

    Partial counts challengers incompletely scored when the vote returns.
    A revisit offer buys answers for an older accepted model after offer one.
    Count each such offer once, even if several old models are refined.
    Reference purchases exclude the initial work charged to offer one.
    """
    require(len(records)==len(hits)-1,label+" trajectory length")
    offsets = tuple(accumulate(sizes, initial=0))[:-1]
    paid = switches = early = revisit_offers = reference_paid = 0
    previous = []
    history = [0]
    for i,r in enumerate(records,1):
        require(set(r)=={"decision","failed_task","depths","paid","switches"},label+" fields")
        require(type(r["paid"]) is int and type(r["switches"]) is int and
                0<=r["switches"]<=r["paid"],label+" malformed costs")
        depths = r["depths"]
        require(len(depths)==i+1,label+" model count")
        visible = []
        for j,row in enumerate(depths):
            require(len(row)==len(sizes),label+" task count")
            for g,(d,n) in enumerate(zip(row,sizes,strict=True)):
                old = previous[j][g] if j<len(previous) else 0
                require(type(d) is int and old<=d<=n and (d==n or d%batch==0),
                        label+" invalid batch")
                if j<i and j not in history:
                    require(d==old,label+" queried rejected model")
            if j==i or j in history:
                lower = [hits[j].count(1,a,a+d) for a,d in zip(offsets,row,strict=True)]
                upper = [x+n-d for x,n,d in zip(lower,sizes,row,strict=True)]
                visible.append((lower,upper))
        paid+=r["paid"]
        switches+=r["switches"]
        require(paid==sum(map(sum,depths)),label+" unaccounted charge")
        challenger_paid = sum(depths[-1])
        if i > 1:
            old_purchases = r["paid"] - challenger_paid
            reference_paid += old_purchases
            revisit_offers += int(old_purchases > 0)
        if policy != "lazy":
            require(sum(depths[0]) == sum(sizes), label + " incomplete initial model")
            if i in accepted or policy == "complete":
                require(challenger_paid == sum(sizes), label + " incomplete required census")
        candidate = visible.pop()
        failed = r["failed_task"]
        if i in accepted:
            require(failed is None and r["decision"]=="ship" and all(
                100*(prior[1][t]-candidate[0][t])<=3*n
                for prior in visible for t,n in enumerate(sizes)
            ),label+" acceptance does not follow")
            history.append(i)
        else:
            require(type(failed) is int and 0<=failed<len(sizes) and r["decision"]=="block" and
                    any(100*(prior[0][failed]-candidate[1][failed])>3*sizes[failed] for prior in visible),
                    label+" no block witness")
            for t in order:
                if t == failed:
                    break
                require(
                    all(100 * (prior[1][t] - candidate[0][t]) <= 3 * sizes[t] for prior in visible),
                    label + " uncertified task before claimed first blocker",
                )
        early += int(challenger_paid < sum(sizes))
        previous = depths
    if policy=="complete":
        require(paid==sum(sizes)*len(hits),label+" incomplete census")
    if exact:
        rebuilt = replay(sizes, hits, policy, order, batch)
        require(plain(rebuilt) == plain(records), label + " different online replay")
    return dict(
        paid=paid,
        switches=switches,
        partial=early,
        revisit_offers=revisit_offers,
        reference_paid=reference_paid,
    )


def audit(name, steps, hits, info, row, *, exact):
    require(set(row)=={"run","steps","local","receipt","audits"} and row["run"]==name and
            plain(row["steps"])==plain(steps), name+" identities")
    counts = [[data.count(1,a,b) for a,b in pairwise(v.OFFSETS)] for data in hits]
    local = sorted(set(v.release_truth(counts)[0]))
    accepted = truth(counts)
    require(plain(row["local"])==plain(local),name+" wrong local decisions")
    receipt = row["receipt"]
    minimum = check(SIZES, counts, receipt)
    require(accepted==receipt["accepted"], name+" wrong accepted models")
    require(row["audits"].keys()==CONFIGS.keys(), name+" sensitivity design")
    summary = {}
    for variant,(order,batch) in CONFIGS.items():
        by = row["audits"][variant]
        require(by.keys()==set(POLICIES),name+" wrong policy set")
        summary[variant] = {}
        # A valid prefix certificate alone does not identify the policy
        # that bought it. Always replay the bills used by the primary test.
        replay_policies = exact or variant == "main"
        for method in POLICIES:
            item = compare_rows(name+" "+variant+" "+method,hits,SIZES,accepted,by[method],
                                order,batch,method,replay_policies)
            require(item["paid"]>=minimum,name+" below proved minimum")
            summary[variant][method] = item
        for earlier,later in pairwise(POLICIES):
            for a,b in zip(by[earlier],by[later],strict=True):
                require(a["failed_task"]==b["failed_task"],name+" first blocker mismatch")
                require(all(x>=y for u,w in zip(a["depths"],b["depths"],strict=True)
                        for x,y in zip(u,w,strict=True)), name+" purchase not contained")
    return dict(name=name,available=info,offers=len(steps)-1, local=len(local)-1,
                peak=len(accepted)-1, local_only=len(set(local)-set(accepted)),
                peak_only=len(set(accepted)-set(local)),minimum=minimum, methods=summary)

def effects(values, *, primary=False):
    rng = Random(812903)
    n = len(values)
    means = [sum(values[rng.randrange(n)] for _ in range(n))/n for _ in range(10000)]
    interval = quantiles(means,n=40,method="inclusive")
    avg = fmean(values)
    return dict(mean=avg,lo=interval[0],hi=interval[-1],wins=sum(x>0 for x in values),
                minimum=min(values), maximum=max(values),
                material=(avg>=0.02 and min(values)>=0 and interval[0]>0) if primary else None)


def summarize(runs, *, panel=None):
    counts = {k:sum(x[k] for x in runs) for k in
              ("offers","local","peak","local_only","peak_only","minimum")}
    methods = {}
    for variant in CONFIGS:
        bills = [r["methods"][variant] for r in runs]
        savings = [1-b["lazy"]["paid"]/b["commit"]["paid"] for b in bills]
        metrics = {p:{k:sum(b[p][k] for b in bills) for k in METRICS}
                   for p in POLICIES}
        primary = panel == "additional" and variant == "main"
        methods[variant] = dict(totals=metrics,effect=effects(savings, primary=primary))
    return dict(runs=runs,counts=counts,methods=methods)


# The source contains a one-checkpoint run. It cannot provide a release
# comparison. Keep the exclusion tied to fixed input identity and step.
SINGLETONS = {("dolma1.7-no-math-no-code","1B",4):57500}


def panel_runs(folder, mixtures):
    short={key:step for key,step in SINGLETONS.items() if key[0] in mixtures}
    if short:
        with (folder/"ineligible.csv").open(encoding="utf8",newline="") as f:
            reader=csv.DictReader(f)
            require(reader.fieldnames==["mixture","size","seed","step","items","suite","hits_sha256"],
                    "wrong exclusion header")
            actual=list(reader)
        require(len(actual)==len(short),"wrong number of excluded runs")
        for row,((mix,size,seed),step) in zip(actual,sorted(short.items()),strict=True):
            require(None not in row and (row["mixture"],row["size"],row["seed"],row["step"])==
                    (mix,size,str(seed),str(step)) and row["items"]==str(v.N)
                    and row["suite"]==v.SUITE and row["hits_sha256"]==
                    "65b1866d99a587827b8e567ed7c6e7ba6a09bad621cb16f857732f451e3d8363",
                    "singleton identity or step")
    return v.panels(folder,mixtures=mixtures,exclusions=frozenset(short))


def verify(root=v.ROOT, *, exact=False, panels=("development","additional")):
    result = {}
    for panel in panels:
        development = panel=="development"
        mixes = v.MIXTURES if development else NEW_MIXES
        folder = root/("decision_inputs" if development else "peak_inputs")
        dest = root/"peaks"/panel
        runs = []
        for name,_,_,steps,hits,info in panel_runs(folder,mixes):
            row = read(dest/(name+".json.gz"))
            runs.append(audit(name,steps,hits,info,row,exact=exact))
        require({x["name"]+".json.gz" for x in runs}=={x.name for x in dest.glob("*.json.gz")},
                panel+" trajectory coverage")
        s = summarize(runs, panel=panel)
        if development:
            require(s["counts"]["offers"]==500 and s["counts"]["local"]==332,
                    "development census no longer matches")
        result[panel] = s
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,nargs="?",default=v.ROOT)
    parser.add_argument("--panel",choices=["development","additional"])
    parser.add_argument(
        "--exact", action="store_true", help="also replay reverse-order and single-item policies"
    )
    parser.add_argument(
        "--json", action="store_true",
        help="emit per-run bills and missing/extra steps under runs[].available",
    )
    args = parser.parse_args()
    panels = (args.panel,) if args.panel else ("development","additional")
    reports = verify(args.root,exact=args.exact,panels=panels)
    if args.json:
        print(json.dumps(reports,indent=2,allow_nan=False))
        return
    print("Partial counts incomplete challengers at the vote. After offer one, reference_paid "
          "counts new answers from older accepted models. revisit_offers counts affected offers.")
    for panel, result in reports.items():
        totals = result["counts"]
        print(panel, len(result["runs"]), "runs,", totals)
        for rule in ("peak", "local"):
            print(f"  {rule} approved {totals[rule]}, blocked {totals['offers'] - totals[rule]}")
        missing = sum(len(run["available"]["missing"]) for run in result["runs"])
        extra = sum(len(run["available"]["extra"]) for run in result["runs"])
        print(f"  Against nominal cadence, {missing} steps missing, {extra} extra. "
              "Use --json for individual trajectories.")
        for name, row in result["methods"].items():
            x = row["effect"]
            verdict = "descriptive" if x["material"] is None else f"material {x['material']}"
            print(f"{name} Lazy vs Commit {x['mean']:.5%} [{x['lo']:.5%}, {x['hi']:.5%}], "
                  f"{x['wins']} wins, {verdict}")
            for p,s in row["totals"].items():
                print(" ",p,s)
    print("All task peaks, prefix decisions, purchase inclusions and minimum receipts agree.")
    print("Replayed purchases and switch counts for all variants." if args.exact else
          "Replayed the main policies. Use --exact to replay both sensitivities too.")


if __name__=="__main__":
    main()
