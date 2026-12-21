"""Prove the offline cost of first-failure disclosure, order and batching.

Standard library only. Price every submitted witness against the original
responses and recalculate each minimum with independent reverse recurrences.
Use --exact for the additional replay of all online controls.
"""

import argparse
from itertools import pairwise
import json
from pathlib import Path
from statistics import fmean

from scripts.backward_prefix import minimum as prefix_cost
from scripts.bit_check import minimum as bit_cost
import verify_peaks as p
from verify_peaks import require

PANELS = {"development": ("decision_inputs", p.v.MIXTURES), "additional": ("peak_inputs", p.NEW_MIXES)}
FIELDS = ("verdicts", "first", "order", "batches", "lazy")


def check_task(rows, events, packet):
    """Check counts or depth choices, feasibility and optimality separately."""
    n = len(rows[0])
    d = (3 * n) // 100
    scores = [r.count(1) for r in rows]
    require(type(packet) is dict and set(packet) == {"bits", "single", "batches"}, "task schema")
    prices = []
    for key, batch in (("bits", 0), ("single", 1), ("batches", 64)):
        columns = packet[key]
        require(type(columns) is list and len(columns) == len(rows), key + " record count")
        price = 0
        prior = []
        for numbers, score, response, event in zip(columns, scores, rows, events, strict=True):
            if batch:
                depth = numbers
                require(type(depth) is int and 0 <= depth <= n, "invalid purchase depth")
                require(depth == n or depth % batch == 0, "partial nonfinal batch")
                a = response.count(1, 0, depth)
                b = depth - a
            else:
                require(type(numbers) is list and len(numbers) == 2 and
                        all(type(x) is int for x in numbers), "answer counts")
                a, b = numbers
                require(0 <= a <= score and 0 <= b <= n - score, "unavailable bits")
            if event in ("ship", "clear"):
                require(all(a + miss >= n - d for _, miss in prior), "unproved pass")
            if event == "fail":
                require(any(hit + b > n + d for hit, _ in prior), "unproved block")
            if event in ("initial", "ship"):
                prior.append((a, b))
            price += a + b
        minimum = prefix_cost(rows, events, batch) if batch else bit_cost(n, scores, events)
        require(price == minimum, f"{key} costs {price}, backward optimum {minimum}")
        prices.append(price)
    require(prices[0] <= prices[1] <= prices[2], "task nesting")
    return tuple(prices)


def classify(counts, order):
    """Directly compare against every earlier accepted score on every task."""
    accepted = [counts[0]]
    labels = [["initial"] for _ in p.SIZES]
    for candidate in counts[1:]:
        bad = {t for scores in accepted for t, n in enumerate(p.SIZES)
               if 100 * (scores[t] - candidate[t]) > 3 * n}
        if not bad:
            accepted.append(candidate)
        status = "clear" if bad else "ship"
        for t in order:
            if status == "clear" and t in bad:
                labels[t].append("fail")
                status = "skip"
            else:
                labels[t].append(status)
    return labels


def trajectory(folder, panel, name, steps, hits, info, submitted, exact):
    require(type(submitted) is dict and set(submitted) == {"steps", "main", "reverse"}
            and p.plain(submitted["steps"]) == p.plain(steps), "steps")
    primary = p.read(folder / "peaks" / panel / (name + ".json.gz"))
    audit = p.audit(name, steps, hits, info, primary, exact=exact)
    slices = [[r[a:b] for r in hits] for a, b in pairwise(p.v.OFFSETS)]
    counts = list(zip(*[[r.count(1) for r in col] for col in slices], strict=True))
    results = {"run": name, "offers": len(steps) - 1}
    cache = {}
    for variant in ("main", "reverse"):
        events = classify(counts, p.CONFIGS[variant][0])
        bill = []
        for j, (rows, labels, packet) in enumerate(zip(slices, events, submitted[variant], strict=True)):
            key = j, tuple(labels), p.plain(packet)
            if key not in cache:
                try:
                    cache[key] = check_task(rows, labels, packet)
                except (ValueError, ArithmeticError) as exc:
                    raise ValueError(f"{name} {variant} task {j} | {exc}") from exc
            bill.append(cache[key])
        costs = [audit["minimum"], *map(sum, zip(*bill, strict=True)),
                 audit["methods"][variant]["lazy"]["paid"]]
        require(all(x <= y for x, y in pairwise(costs)), "non-nested proof charges")
        results[variant] = dict(zip(FIELDS, costs, strict=True))
    single = audit["methods"]["single"]["lazy"]["paid"]
    require(single >= results["main"]["order"], "single Lazy below prefix minimum")
    results["main"]["single_lazy"] = single
    return results


def totals(runs, variant):
    table = [r[variant] for r in runs]
    sums = {k: sum(v[k] for v in table) for k in table[0]}
    above = [v["lazy"] - v["batches"] for v in table]
    charges = [v["lazy"] for v in table]
    return dict(pooled=sums, largest_gap=max(above), smallest_gap=min(above),
                pooled_fraction=sum(above) / sum(charges),
                run_fraction=fmean(x / y for x, y in zip(above, charges, strict=True)))


def verify(root=p.v.ROOT, *, witness=None, exact=False):
    root = Path(root)
    location = root / "order" if witness is None else Path(witness)
    answer = {}
    for panel, (folder, mixtures) in PANELS.items():
        entries = p.read(location / (panel + ".json.gz"))
        require(type(entries) is dict, "expected keyed runs")
        runs = []
        for name, _, _, steps, hits, info in p.panel_runs(root / folder, mixtures):
            require(name in entries, "missing proof for " + name)
            runs.append(trajectory(root, panel, name, steps, hits, info, entries[name], exact))
        require({r["run"] for r in runs} == set(entries), "unexpected run identity")
        answer[panel] = dict(runs=runs, main=totals(runs, "main"), reverse=totals(runs, "reverse"))
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=p.v.ROOT)
    parser.add_argument("--witness", type=Path, help="regenerated proof folder")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--exact", action="store_true")
    a = parser.parse_args()
    results = verify(a.root, witness=a.witness, exact=a.exact)
    if a.json:
        print(json.dumps(results, indent=2))
        return
    for panel, details in results.items():
        print(panel, len(details["runs"]), "runs")
        for variant in ("main", "reverse"):
            item = details[variant]
            print(variant, item["pooled"])
            print(f"Lazy payments above minimum as share of paid {item['pooled_fraction']:.4%}.")
    print("All offline proof minima agree with their witnesses.")


if __name__ == "__main__":
    main()
