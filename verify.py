"""Reconcile recorded decisions, group counts and actual GPU timings with no dependencies."""

from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
D = ROOT / "results"


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def near(a, b):
    check(math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12), f"{a} != {b}")


def rows(name):
    with (D / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def read(name):
    return json.loads((D / name).read_bytes())


def outcomes(summary):
    updates = rows("updates.csv")
    check([int(r["candidate"]) for r in updates] == list(range(64)), "missing update")
    by = defaultdict(list)
    for row in rows("locales.csv"):
        by[int(row["candidate"])].append(row)
    blocked = set()
    higher = set()
    for i, update in enumerate(updates):
        group = by[i]
        check(len({r["locale"] for r in group}) == len(group) == 8, "missing locale")
        old = sum(int(r["old_correct"]) for r in group)
        new = sum(int(r["new_correct"]) for r in group)
        n = sum(int(r["rows"]) for r in group)
        check(old == summary["eligible"] and n == summary["rows"], "different populations")
        for r in group:
            eligible, lost = int(r["old_correct"]), int(r["lost"])
            check(eligible // 20 + 1 == int(r["first_block"]), "incorrect cutoff")
            check(eligible - lost + int(r["gained"]) == int(r["new_correct"]), "inconsistent flips")
            if 20 * lost > eligible:
                blocked.add(i)
        if new > old:
            higher.add(i)
        check((i in blocked) == (update["truth"] == "block"), "changed census decision")
        near(new / n, update["accuracy"])
        near((new - old) / n, update["net_change"])
    check(
        len(blocked) == summary["blocked"]
        and len(higher & blocked) == summary["higher_accuracy_but_blocked"],
        "changed totals",
    )
    print(
        f"Reconstructed {len(blocked)} violations from 512 locale counts. {len(higher & blocked)} gained accuracy."
    )
    return updates, blocked


def decisions(summary, updates, blocked):
    calls = defaultdict(list)
    decisions = defaultdict(list)
    unique = set()
    misses = []
    with gzip.open(D / "trials.csv.gz", "rt", encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            i, j = int(r["candidate"]), int(r["repeat"])
            name = r["method"]
            key = (i, j, name)
            check(
                0 <= i < 64 and 0 <= j < 128 and key not in unique and name in summary["policies"],
                "audit ID",
            )
            unique.add(key)
            count = int(r["calls"])
            check(
                0 < count <= summary["eligible"] and r["block"] in ("0", "1"),
                "invalid audit record",
            )
            if name.endswith("_25"):
                check(count == summary["eligible"] // 4, "fixed budget exceeded")
            calls[i, name].append(count)
            mistake = (i in blocked) != (r["block"] == "1")
            decisions[i, name].append(mistake)
            if name == "focused" and mistake and i in blocked:
                misses.append((i, j, count))
    check(len(unique) == 64 * 128 * 8, "wrong number of audit records")
    for method, metrics in summary["policies"].items():
        for i, u in enumerate(updates):
            near(mean(calls[i, method]), u[method + "_calls"])
            check(sum(decisions[i, method]) == int(u[method + "_errors"]), "wrong errors")
        near(mean(float(u[method + "_calls"]) for u in updates), metrics["mean_calls"])
        for group, kind in ((True, "misses"), (False, "false_blocks")):
            bad = sum(sum(decisions[i, method]) for i in range(64) if (i in blocked) == group)
            check(bad == metrics[kind], "wrong error count")
            near(
                mean(c for i in range(64) if (i in blocked) == group for c in calls[i, method]),
                metrics["calls_block" if group else "calls_ship"],
            )
    for method, adv in summary["advantages"].items():
        near(
            mean(
                (float(r[method + "_calls"]) - float(r["focused_calls"])) / summary["eligible"]
                for r in updates
            ),
            adv["mean"],
        )
    check(
        misses == [(r["candidate"], r["repeat"], r["calls"]) for r in read("misses.json")],
        "misses differ",
    )
    for r in rows("witness.csv"):
        if r["truth"] == "ship":
            check(int(r["calls"]) == summary["eligible"], "non-census pass")
    near(mean(int(r["calls"]) for r in rows("witness.csv")), read("witness.json")["mean_calls"])
    print(
        f"Checked {len(unique):,} audit records against update costs and errors. Focused misses {misses}."
    )


def transfer():
    data = rows("transfer.csv")
    summary = read("transfer.json")
    for control, key in (("0", "per_ten"), ("1", "control_per_ten")):
        group = [r for r in data if r["control"] == control]
        check(len(group) == 10, "transfer coverage")
        for metric, v in summary[key].items():
            near(sum(float(r[metric]) for r in group), v)
    ten = summary["per_ten"]
    near(
        summary["upfront_tokens"] * 10 / (ten["uniform_gate_tokens"] - ten["focused_tokens"]),
        summary["break_even_migrations"],
    )
    details = rows("parents_updates.csv")
    for p in rows("parents.csv"):
        matches = [r for r in details if r["parent"] == p["parent"]]
        check(len(matches) == 64, "parent missing updates")
        near(
            mean((float(r["uniform"]) - float(r["focused"])) / int(p["eligible"]) for r in matches),
            p["saved_fraction"],
        )
        for method in ("focused", "uniform"):
            for kind, truth in (("misses", "block"), ("false_blocks", "ship")):
                near(
                    sum(int(r[method + "_errors"]) for r in matches if r["truth"] == truth),
                    p[method + "_" + kind],
                )
    print("Reconciled four additional panels, ten migrations and ten identity controls.")


def benchmarks():
    records = rows("timings.csv")
    check(
        len(records) == 288 and all(int(r["class_changes"]) == 0 for r in records),
        "changed timed classes",
    )
    for m in read("timing_summary.json")["methods"]:
        group = [r for r in records if all(r[k] == str(m[k]) for k in ("scope", "method", "batch"))]
        check(len(group) == m["runs"], "missing timings")
        elapsed = [int(r["ns"]) for r in group]
        near(median(elapsed) / 1e6, m["p50_ms"])
        near(1e9 * sum(int(r["items"]) for r in group) / sum(elapsed), m["throughput"])
        near(max(int(r["peak_allocated_bytes"]) for r in group), m["peak_allocated_bytes"])
    print(
        f"Recomputed GPU medians and throughput from {sum(int(r['items']) for r in records):,} recorded decisions."
    )


if __name__ == "__main__":
    for path in (ROOT / "docs").glob("*.sha256"):
        records = path.read_text().strip().splitlines()
        check(bool(records), path.name)
        for row in records:
            digest, name = row.split()
            check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    data = read("summary.json")
    decisions(data, *outcomes(data))
    transfer()
    benchmarks()
    print(
        "Verified recorded arithmetic. Run reproduce.sh to recompute predictions and risk checks."
    )
