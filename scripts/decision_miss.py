"""Explain fresh false clearances and replay their costs against the census path."""

import argparse
import csv
import gzip
from itertools import groupby, pairwise
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_decisions as v

POLICIES = ("fresh", "oracle_fresh")


def clearance(row):
    return row["truth"] == "block" and row["decision"] == "ship"


def cases(folder):
    """Select only affected live repetitions and their same-seed controls."""

    def key(r):
        return r["run"], int(r["rep"])

    with (folder / "paths.csv").open(encoding="utf8", newline="") as stream:
        bills = {
            (key(r), r["policy"]): r for r in csv.DictReader(stream) if r["policy"] in POLICIES
        }
    found = {}
    count = 0
    with gzip.open(folder / "offers.csv.gz", "rt", encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        v.require(reader.fieldnames == v.HEADER, "unexpected offer schema")
        for trial, group in groupby(reader, key):
            paths = {p: [] for p in POLICIES}
            for row in group:
                if row["policy"] in paths:
                    paths[row["policy"]].append(row)
            misses = sum(map(clearance, paths["fresh"]))
            v.require(misses == int(bills[trial, "fresh"]["false_clear"]), "miss count")
            if misses:
                v.require(trial not in found, "duplicate trial")
                found[trial] = paths, {p: bills[trial, p] for p in POLICIES}
                count += misses
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    v.require(count == summary["policies"]["fresh"]["false_clear"], "fresh miss total")
    return found


def witness(old, new, orders, depths, den):
    """Expose the exact first wealth crossing for each truly regressed task."""
    for g, task in enumerate(v.TASKS):
        a, b = v.OFFSETS[g : g + 2]
        full = old.count(1, a, b), new.count(1, a, b)
        if full[0] - full[1] < v.LIMIT[g]:
            continue
        d = depths[g]
        sampled = [sum(row[a + q] for q in orders[g][:d]) for row in (old, new)]
        prior_d, prior = 0, v.SCALE
        for t, certain, clear, block in v.evidence(old, new, a, orders[g]):
            v.require(certain is None and block < den * v.SCALE * len(v.TASKS), "unexpected veto")
            if clear >= den * v.SCALE:
                v.require(t == d, "wrong crossing depth")
                yield (
                    f"  {task} full {full[0]:,} -> {full[1]:,} of {b - a:,} "
                    f"(loss {full[0] - full[1]}, block at {v.LIMIT[g]})"
                )
                yield f"  sampled {sampled[0]} -> {sampled[1]} of {d} correct"
                yield (
                    f"  clear wealth {prior / v.SCALE:,.2f}x at {prior_d} -> "
                    f"{clear / v.SCALE:,.2f}x at {d} (threshold {den:,}x)"
                )
                break
            prior_d, prior = t, clear
        else:
            raise ValueError("missing crossing")


def replay(name, rep, steps, hits, paths, bills):
    """The forced copy switches on census decisions but pays for its own samples."""
    n = len(steps) - 1
    den = 40 * n
    v.require(all(len(rows) == n for rows in paths.values()), "incomplete path")
    refs = {p: 0 for p in POLICIES}
    caches = {p: v.Cache() for p in POLICIES}
    paid = {p: 0 for p in POLICIES}
    totals = [[row.count(1, a, b) for a, b in pairwise(v.OFFSETS)] for row in hits]
    lines = [f"{name}  rep {rep}  (rep and offer indices start at zero)"]
    for i in range(n):
        j = i + 1
        orders = v.draw(name, rep, i)
        votes = {}
        fees = []
        old_refs = tuple(steps[refs[p]] for p in POLICIES)
        for p in POLICIES:
            r = paths[p][i]
            ref = refs[p]
            label = f"{name} rep {rep} {p} offer {i}"
            if ref not in votes:
                votes[ref] = v.exact_votes(hits[ref], hits[j], orders, [den])[den]
            decision, group, reason, rounds, depths = votes[ref]
            veto = any(a - b >= k for a, b, k in zip(totals[ref], totals[j], v.LIMIT, strict=True))
            truth = "block" if veto else "ship"
            ship = (decision if p == "fresh" else truth) == "ship"
            items = tuple(frozenset(o[:d]) for o, d in zip(orders, depths, strict=True))
            reuse = int(r["reuse"])
            caches[p].account(depths, reuse, ship, True, label, items)
            cost = 2 * sum(depths) - reuse
            expected = dict(
                run=name,
                rep=rep,
                policy=p,
                offer=i,
                ref=steps[ref],
                step=steps[j],
                truth=truth,
                decision=decision,
                group=group,
                reason=reason,
                rounds=rounds,
                reference=sum(depths) - reuse,
                candidate=sum(depths),
                paid=cost,
                reuse=reuse,
                **dict(zip(v.TASKS, depths, strict=True)),
            )
            v.compare({k: str(x) for k, x in expected.items()}, r, label)
            refs[p] = j if ship else ref
            paid[p] += cost
            fees.append(cost)
            if p == "fresh" and clearance(r):
                lines.append(
                    f"Offer {i}  {steps[ref]:,} -> {steps[j]:,}  false clearance in {rounds} rounds"
                )
                lines.extend(witness(hits[ref], hits[j], orders, depths, den))
        if clearance(paths["fresh"][i]) or old_refs[0] != old_refs[1] or fees[0] != fees[1]:
            lines.append(
                f"Challenger {steps[j]:,}  fresh vs forced  refs {old_refs[0]:,} / {old_refs[1]:,}  "
                f"paid {fees[0]:,} / {fees[1]:,} ({fees[0] - fees[1]:+,})"
            )
        if old_refs[0] != old_refs[1] and refs["fresh"] == refs["oracle_fresh"]:
            same = caches["fresh"].items == caches["oracle_fresh"].items
            lines.append(
                f"  Same incumbent again at {steps[j]:,}, caches {'match' if same else 'differ'}"
            )
    if refs["fresh"] != refs["oracle_fresh"]:
        lines.append("  Incumbents still differ at the end of the path")
    for p in POLICIES:
        v.require(
            paid[p] == int(bills[p]["paid"]) and steps[refs[p]] == int(bills[p]["final"]),
            p + " path totals",
        )
    lines.append(
        f"Path totals  fresh {paid['fresh']:,} vs forced {paid['oracle_fresh']:,} "
        f"({paid['fresh'] - paid['oracle_fresh']:+,} scores)  "
        f"final {steps[refs['fresh']]:,} / {steps[refs['oracle_fresh']]:,}"
    )
    return "\n".join(lines)


def report(root):
    selected = cases(root / "decisions")
    needed = {name for name, rep in selected}
    data = {
        name: (steps, hits)
        for name, _, _, steps, hits, _ in v.panels(root / "decision_inputs")
        if name in needed
    }
    v.require(data.keys() == needed, "missing decision inputs")
    return (
        "\n\n".join(
            replay(name, rep, *data[name], *records) for (name, rep), records in selected.items()
        )
        or "No fresh false clearances."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=v.ROOT)
    print(report(parser.parse_args().root))
