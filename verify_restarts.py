"""Verify grouped restarts against the original incumbent study, without NumPy.

The quick pass checks the three controls, path semantics, feasible stopping
depths and cache sizes. Across a change of order, the depths alone need not
identify the overlap. Use --exact to reconstruct all orders and purchases.
"""

import argparse
import csv
import gzip
from itertools import pairwise
import json
from pathlib import Path

import verify_decisions as v
from verify_trajectories import require

POLICIES = ("fresh", "pairs", "fours", "eights", "once", "shared", "limited")
CONTROLS = ("fresh", "shared", "limited")
WIDTH = {"fresh": 1, "pairs": 2, "fours": 4, "eights": 8}


def design(policy, offer, count):
    """Return the original seed marker and full-path risk denominator."""
    if policy in WIDTH:
        marker = offer - offer % WIDTH[policy]
    elif policy == "once" and offer == 0:
        marker = 0
    else:
        marker = "all"
    return marker, 40 * count * (2048 if policy == "limited" and offer else 1)


def purchase(cache, history, marker, depths, reuse, ship, label, items):
    """Model a retained cache as a union of one prefix per past order.

    Orders never return after rotation. All answers inside the current
    prefix are certain hits. Only older purchases outside it can add hits.
    The exact mode instead intersects actual sets of task-relative IDs.
    """
    same = history and history[-1][0] == marker
    if items is None and same:
        prefix = history[-1][1]
        certain = sum(map(min, prefix, depths))
        outside = cache.total - sum(prefix)
        require(certain <= reuse <= certain + outside, label + " retained prefix")
    cache.account(depths, reuse, ship, True, label, items)
    if ship:
        return ((marker, depths),)
    if same:
        depths = tuple(map(max, history[-1][1], depths))
        history = history[:-1]
    return history + ((marker, depths),)


def check_run(name, steps, hits, rows, controls, *, exact=False, reps=v.REPS):
    """Consume a run in ledger order, retaining at most one repetition of offers."""
    totals = [tuple(row.count(1, a, b) for a, b in pairwise(v.OFFSETS)) for row in hits]
    oracle, _, _ = v.release_truth(totals)
    count = len(steps) - 1
    bills = []
    for rep in range(reps):
        states = {p: v.State() for p in POLICIES}
        caches = {p: v.Cache() for p in POLICIES}
        ledger = {}
        for p in POLICIES:
            ledger[p] = [next(rows, None) for _ in range(count)]
            if p in CONTROLS:
                for i, row in enumerate(ledger[p]):
                    require(row == next(controls, None), f"{name} rep {rep} {p} offer {i} control")
        orders = {}
        for i in range(count):
            j = i + 1
            designs = {p: design(p, i, count) for p in POLICIES}
            computed = {}
            if exact:
                # All policies that use a marker share its draw. Keep only
                # current groups, even when the incumbent outlives a group.
                active = {marker for marker, _ in designs.values()}
                orders = {m: orders[m] if m in orders else v.draw(name, rep, m) for m in active}
                budgets = {}
                for p, (marker, den) in designs.items():
                    budgets.setdefault((marker, states[p].incumbent), set()).add(den)
                for (marker, ref), limits in budgets.items():
                    computed[marker, ref] = v.exact_votes(
                        hits[ref], hits[j], orders[marker], sorted(limits)
                    )

            votes, charges, samples = {}, {}, {}
            for p, state in states.items():
                label = f"{name} rep {rep} {p} offer {i}"
                row = ledger[p][i]
                ref = state.incumbent
                marker, den = designs[p]
                identity = name, str(rep), p, str(i), str(steps[ref]), str(steps[j])
                require(
                    row is not None
                    and None not in row
                    and None not in row.values()
                    and tuple(row[k] for k in v.HEADER[:6]) == identity,
                    label + " identity",
                )
                losses = tuple(a - b for a, b in zip(totals[ref], totals[j], strict=True))
                veto = any(x >= k for x, k in zip(losses, v.LIMIT, strict=True))
                require(row["truth"] == ("block" if veto else "ship"), label + " local truth")
                depths = tuple(int(row[t]) for t in v.TASKS)
                vote = row["decision"], int(row["group"]), row["reason"], int(row["rounds"]), depths
                v.bounds(vote, losses, label)
                require(votes.setdefault((marker, ref, den), vote) == vote, label + " paired vote")
                candidate = sum(depths)
                reuse, paid = int(row["reuse"]), int(row["paid"])
                require(
                    candidate == int(row["candidate"])
                    and candidate - reuse == int(row["reference"])
                    and paid == 2 * candidate - reuse,
                    label + " charges",
                )
                key = marker, ref, state.history, depths
                require(charges.setdefault(key, reuse) == reuse, label + " paired reuse")
                items = None
                if exact:
                    require(computed[marker, ref][den] == vote, label + " exact audit")
                    if (marker, depths) not in samples:
                        samples[marker, depths] = tuple(
                            frozenset(o[:d]) for o, d in zip(orders[marker], depths, strict=True)
                        )
                    items = samples[marker, depths]
                ship = row["decision"] == "ship"
                state.history = purchase(
                    caches[p], state.history, marker, depths, reuse, ship, label, items
                )
                state.incumbent = j if ship else ref
                state.other_reference += ref != oracle[i]
                state.false_clear += ship and veto
                state.false_block += not ship and not veto
                state.paid += paid
                state.reuse += reuse
        for p, state in states.items():
            bills.append(
                dict(
                    run=name,
                    rep=rep,
                    policy=p,
                    offers=count,
                    census=v.N * len(steps),
                    **{k: getattr(state, k) for k in v.PATH_TOTALS},
                    final=steps[state.incumbent],
                    oracle_final=steps[oracle[-1]],
                )
            )
    return bills


def summarize(runs, policies_order=POLICIES):
    """Reconstruct the equal-run contrasts from total paid scores per run."""
    policies = {
        p: dict.fromkeys(("paths", *v.PATH_TOTALS, "any_error", "wrong_final"), 0)
        for p in policies_order
    }
    contrasts = {p: [] for p in policies_order}
    details = []
    checkpoints = 0
    for name, mixture, size, length, bills in runs:
        checkpoints += length
        paid = dict.fromkeys(policies_order, 0)
        for bill in bills:
            p = bill["policy"]
            paid[p] += bill["paid"]
            out = policies[p]
            out["paths"] += 1
            for field in v.PATH_TOTALS:
                out[field] += bill[field]
            out["any_error"] += bool(bill["false_clear"] or bill["false_block"])
            out["wrong_final"] += bill["final"] != bill["oracle_final"]
        for p in policies_order:
            saving = 1 - paid[p] / paid["fresh"]
            contrasts[p].append((mixture, size, saving))
            details.append(
                dict(
                    run=name,
                    mixture=mixture,
                    size=size,
                    policy=p,
                    paid=paid[p],
                    fresh=paid["fresh"],
                    saving=saving,
                )
            )
    for p, values in contrasts.items():
        savings = [r[2] for r in values]
        if len(set(savings)) == 1:
            mean = lo = hi = savings[0]
        else:
            interval = v.effects(values)
            mean, lo, hi = (interval[k] for k in ("mean", "lo", "hi"))
        policies[p].update(
            mean=mean,
            lo=lo,
            hi=hi,
            min=min(savings),
            max=max(savings),
            wins=sum(x > 0 for x in savings),
        )
    return details, dict(
        runs=len(runs), checkpoints=checkpoints, offers=checkpoints - len(runs), policies=policies
    )


def anchors(rows):
    """Skip only the two census-forced arms of the earlier experiment."""
    for row in rows:
        require(row["policy"] in v.POLICIES and None not in row, "unknown original arm")
        if row["policy"] in CONTROLS:
            yield row


def verify(root=v.ROOT, *, exact=False, progress=None):
    root = Path(root)
    output, original = root / "restarts", root / "decisions"
    runs = []
    with (
        gzip.open(output / "offers.csv.gz", "rt", encoding="utf8", newline="") as source,
        gzip.open(original / "offers.csv.gz", "rt", encoding="utf8", newline="") as previous,
    ):
        rows, prior = csv.DictReader(source), csv.DictReader(previous)
        require(rows.fieldnames == prior.fieldnames == v.HEADER, "unexpected offer schema")
        controls = anchors(prior)
        for name, mix, size, steps, hits, _ in v.panels(root / "decision_inputs"):
            bills = check_run(name, steps, hits, rows, controls, exact=exact, reps=v.REPS)
            runs.append((name, mix, size, len(steps), bills))
            if progress:
                progress(name)
        require(next(rows, None) is None, "extra restart offers")
        require(next(controls, None) is None, "extra control offers")
    paths = [bill for *_, bills in runs for bill in bills]
    v.check_table(output / "paths.csv", paths)
    with (original / "paths.csv").open(encoding="utf8", newline="") as stream:
        controls = anchors(csv.DictReader(stream))
        for bill in paths:
            if bill["policy"] in CONTROLS:
                expected = {k: str(x) for k, x in bill.items()}
                require(next(controls, None) == expected, "original control path differs")
        require(next(controls, None) is None, "extra control paths")
    details, summary = summarize(runs)
    v.check_table(output / "runs.csv", details)
    recorded = json.loads(
        (output / "summary.json").read_text(encoding="utf8"), object_pairs_hook=v.unique_fields
    )
    v.compare(summary, recorded, "summary")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=v.ROOT, help="results directory")
    parser.add_argument("--exact", action="store_true", help="replay every draw and cache hit")
    args = parser.parse_args()
    progress = (lambda name: print("Replayed", name, flush=True)) if args.exact else None
    report = verify(args.root, exact=args.exact, progress=progress)
    print(
        f"Matched all three controls across {report['runs']} runs, "
        f"{report['checkpoints']} checkpoints and {report['offers']} offers."
    )
    for name, row in report["policies"].items():
        print(
            f"{name:7}  {row['paid']:>11,} paid  {row['mean']:+7.2%} vs fresh  "
            f"[{row['lo']:+.2%}, {row['hi']:+.2%}]  {row['wins']} wins  "
            f"{row['any_error']} paths with errors  {row['wrong_final']} wrong final"
        )
    print(
        "Replayed every seeded vote and purchase."
        if args.exact
        else "Checked stop and cache bounds. Use --exact for seeded replay."
    )


if __name__ == "__main__":
    main()
