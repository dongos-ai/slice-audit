"""Recover every second marker from the adaptive five-bit demonstration."""

import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from math import isclose
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.anchor_price import curve, successive_curve
from scripts.decisions import effect
from scripts.five_bits import N, GROUPS, WIDTH, DEPTH, K
from scripts.least_bound import price
from src.least import audit_least
from verify_trajectories import unique_fields

LABELS = tuple(i // WIDTH for i in range(N))
NAMES = dict(fresh="Fresh orders", words="Full plan", least="Least group", shared="Verdict only")
ORDER = 327


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def replay(tie, seed, target, first, counts):
    """The chosen model uses exactly one prior group number."""
    reports = []
    calls = defaultdict(list)

    def choose(old, verdicts):
        return "new" if not verdicts else str(reports[0][0])

    def score(model, ids):
        calls[model].extend(ids.tolist())
        if model in ("ref", "new"):
            return np.ones(len(ids),dtype=bool)
        return (ids // WIDTH != int(model)) | (ids % WIDTH >= K)

    a, b = audit_least([N], "ref", 2, choose, score, groups=[LABELS], count=GROUPS,
                       depth=DEPTH, disclose=reports.append, seeds=(ORDER,tie,seed))
    old, new = (x[0] for x in reports)
    check((old, new) == (target, int(np.random.default_rng([seed,0]).integers(GROUPS))), "wrong public reports")
    check(a.audit.outcome == "ship" and a.audit.calls == DEPTH and b.challenger == str(old), "selection changed")
    check(calls["ref"] == first[:DEPTH] == calls["new"][:DEPTH], "first comparison changed")

    # Cross-check all purchases, including any after the planned prefix.
    lists = [[] for _ in range(GROUPS)]
    for i in first:
        lists[LABELS[i]].append(i)
    cursors = list(map(iter,lists))
    swap = {old:new,new:old}
    order = [next(cursors[swap.get(LABELS[i],LABELS[i])]) for i in first]
    observed = order[:b.audit.calls]
    cache = set(first[:DEPTH])
    extra = [i for i in observed if i not in cache]
    check(calls[str(old)] == observed and calls["new"][DEPTH:] == extra, "query identity")
    check(b.paid == len(observed)+len(extra), "purchase count")
    window = order[:DEPTH]
    items = [i for i in window if LABELS[i]==old]
    hits = len(set(window) & cache)
    check(len(items) == counts[new] and DEPTH-hits == counts[new]-counts[old], "overlap")
    return dict(next=new, value=len(items), hits=hits, calls=b.audit.calls, decision=b.audit.outcome, paid=b.paid,
                errors=sum(i % WIDTH < K for i in items), items=items)


def witness():
    first = np.random.default_rng([ORDER,0]).permutation(N).tolist()
    word = [LABELS[i] for i in first[:DEPTH]]
    counts = [word.count(j) for j in range(GROUPS)]
    target = counts.index(min(counts))
    ties = counts.count(min(counts))
    # Enumerate every possible second report once by selecting a compatible
    # replay seed. These are conditional illustrations, not replications.
    tie = next(s for s in range(5000,6000) if np.random.default_rng([s,0]).integers(ties)==0)
    seeds = {}
    for seed in range(1000):
        if seed==ORDER:
            continue
        new = int(np.random.default_rng([seed,0]).integers(GROUPS))
        seeds.setdefault(new,seed)
        if len(seeds)==GROUPS:
            break
    rows = [replay(tie,seeds[j],target,first,counts) for j in range(GROUPS)]
    check([r["next"] for r in rows]==list(range(GROUPS)), "missing branch")
    check(rows[target]["decision"]=="ship" and rows[target]["items"]==[202] and first[33]==202,
          "identity no longer reproduces the known false pass")
    return dict(mark=target, counts=counts, rows=rows)


def repeat_paths():
    """All 27 continuations of a fixed four-slot prefix with a tie at A and C."""
    initial = "ABCB"
    paths = {}
    for steps in product("ABC", repeat=3):
        previous = original = "A"
        prior, anchor = [initial], [initial]
        for mark in steps:
            prior.append(prior[-1].translate(str.maketrans(previous + mark, mark + previous)))
            anchor.append(initial.translate(str.maketrans(original + mark, mark + original)))
            previous = mark
        paths["".join(steps)] = dict(prior=prior, anchor=anchor)
    return paths


def horizon(two_prefix_overlap):
    """Exact expectations, rounded for display as in scripts/anchor_price.py."""
    anchor = curve(GROUPS, WIDTH, DEPTH)
    prior = successive_curve(GROUPS, WIDTH, DEPTH)
    check(tuple(anchor) == tuple(prior), "different prefix counts")
    check(anchor[2] == DEPTH - two_prefix_overlap, "anchor and two-prefix costs disagree")
    check(all(anchor[t] == prior[t] for t in (1, 2, 3)) and anchor[4] < prior[4], "exchange costs")
    return [
        dict(prefixes=t, prior=f"{float(DEPTH + prior[t]):.9f}", anchor=f"{float(DEPTH + x):.9f}")
        for t, x in anchor.items()
    ]


def table(path, header):
    with path.open(encoding="utf8", newline="") as f:
        rows = csv.DictReader(f, strict=True)
        check(rows.fieldnames == header.split(), f"{path.name} header")
        for row in rows:
            check(None not in row and all(row.values()), f"malformed {path.name} row")
            for key, value in row.items():
                if key not in ("run", "mixture", "size", "policy", "saving"):
                    number = int(value)
                    check(number >= 0 and str(number) == value, f"invalid {key}")
                    row[key] = number
            yield row


def costs(root):
    """Check the viewer's source tables independently of the displayed figures."""
    report = json.loads(
        (root / "summary.json").read_text(encoding="utf8"), object_pairs_hook=unique_fields
    )
    panel = dict(runs=18, checkpoints=518, offers=500)
    check(
        all(type(report.get(k)) is int and report[k] == v for k, v in panel.items())
        and set(report.get("policies", {})) == set(NAMES), "unexpected panel",
    )
    runs = list(table(root / "runs.csv", "run mixture size policy paid fresh saving"))
    amounts = {(r["run"], r["policy"]): r["paid"] for r in runs}
    check(len(amounts) == len(runs) == 72 and min(amounts.values()) > 0, "duplicate or missing runs")
    samples = {p: [r for r in runs if r["policy"] == p] for p in NAMES}
    order = [(r["run"], r["mixture"], r["size"]) for r in samples["fresh"]]
    check(len(order) == 18 and all(
        [(r["run"], r["mixture"], r["size"]) for r in sample] == order
        for sample in samples.values()
    ), "unpaired runs or changed bootstrap order")

    paths = defaultdict(dict)
    layout = {}
    for r in table(root / "paths.csv", (
        "run rep policy offers census paid reuse false_clear false_block other_reference final oracle_final"
    )):
        key = r["run"], r["policy"]
        check(key in amounts and r["rep"] < 32 and r["rep"] not in paths[key], "duplicate or unknown path")
        shape = r["offers"], r["census"], r["oracle_final"]
        check(layout.setdefault(r["run"], shape) == shape and min(shape) > 0, "path panel")
        check(
            r["paid"] > 0 and r["false_clear"] + r["false_block"] <= r["offers"]
            and r["other_reference"] <= r["offers"], "invalid path counts",
        )
        paths[key][r["rep"]] = r
    check(all(len(paths[key]) == 32 for key in amounts), "paths missing")
    check(sum(x[0] for x in layout.values()) == 500, "offer count")

    bills = []
    for policy, name in NAMES.items():
        sample = samples[policy]
        billed = []
        for r in sample:
            local = paths[r["run"], policy].values()
            check(sum(x["paid"] for x in local) == r["paid"], "wrong charges")
            billed.extend(local)
            check(r["fresh"] == amounts[r["run"], "fresh"], "control totals")
            saving = 1 - r["paid"] / r["fresh"]
            check(float(r["saving"]) == saving, "run saving mismatch")
            r["saving"] = saving
        est = effect(sample, "saving")
        values = [r["saving"] for r in sample]
        est.update(min=min(values), max=max(values))
        s = report["policies"][policy]
        check(all(
            type(s.get(k)) is float and isclose(s[k], est[k], rel_tol=0, abs_tol=1e-12)
            for k in ("mean", "lo", "hi", "min", "max")
        ), "interval mismatch")
        totals = {k: sum(r[k] for r in billed) for k in (
            "paid", "reuse", "false_clear", "false_block", "other_reference"
        )}
        totals.update(
            paths=len(billed), wins=sum(x > 0 for x in values),
            any_error=sum(r["false_block"] + r["false_clear"] > 0 for r in billed),
            wrong_final=sum(r["final"] != r["oracle_final"] for r in billed),
        )
        check(all(type(s.get(k)) is int and s[k] == x for k, x in totals.items()), "total or error mismatch")
        errors = totals["false_block"] + totals["false_clear"]
        bills.append(dict(id=policy, name=name, errors=errors, **{k:s[k] for k in ("mean","lo","hi","wins","paid")}))
    vs = [{**r, "contrast": 1 - r["paid"] / amounts[r["run"], "words"]} for r in samples["least"]]
    stats = effect(vs, "contrast")
    return bills, dict(wins=sum(r["contrast"] > 0 for r in vs), **{k:stats[k] for k in ("mean","lo","hi")})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    bills,primary=costs(args.root)
    theory = price()
    data = dict(
        **witness(), theory={k: float(x) for k, x in theory.items()}, costs=bills, pair=primary,
        paths=repeat_paths(), horizon=horizon(theory["exchange"]),
    )
    text=Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    check(text.count("__DATA__")==1, "expected one payload")
    payload=json.dumps(data,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    args.out.write_text(text.replace("__DATA__",payload),encoding="utf8",newline="\n")


if __name__=="__main__":
    main()
