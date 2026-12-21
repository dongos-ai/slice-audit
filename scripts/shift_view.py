"""Export the checked smaller-model panel for offline, per-offer inspection.

Run after verify_shift.py. This is a consistency check on the export.
The standalone verifier reconstructs the actual decisions from score bits.
"""

import argparse
import json
from pathlib import Path

from scripts.shift_contrast import summarize
from scripts.shift_inputs import METHODS, design
from verify_peaks import plain, read, require
from verify_trajectories import unique_fields


MARKER = "__SHIFT_DATA__"
TEMPLATE = Path(__file__).with_suffix(".html")


def pack(row, receipt, orders, steps):
    """Store only the newly purchased prefix, cost and first failure for each vote."""
    n = len(steps) - 1
    name = row["run"]
    require(
        plain(receipt["steps"]) == plain(steps)
        and receipt["run"] == name
        and row["offers"] == n
        and name.rsplit("-", 2)[:2] == [row["mix"], row["size"]],
        "run identity",
    )
    votes = receipt["audits"]
    require(set(votes) == set(orders) == set(METHODS), "order inventory")
    methods = {}
    for label, order in orders.items():
        values = votes[label]
        require(len(values) == n, "offer count")
        short = []
        changed = 0
        for i, item in enumerate(values):
            blocker = item["failed_task"]
            require(
                item["decision"] == votes["large"][i]["decision"]
                and item["decision"] == ("ship" if blocker is None else "block"),
                "decision",
            )
            changed += int(blocker != votes["trained"][i]["failed_task"])
            d = item["depths"]
            old = 0 if i == 0 else sum(map(sum, values[i - 1]["depths"]))
            require(len(d) == i + 2 and sum(map(sum, d)) - old == item["paid"], "prefix bill")
            current = d[-1]
            require(
                len(current) == len(order)
                and (i == 0 or d[:-1] == values[i - 1]["depths"])
                and (
                    blocker is None
                    or (
                        current[blocker] > 0
                        and not any(current[t] for t in order[order.index(blocker) + 1 :])
                    )
                ),
                "unchanged earlier models and first failure",
            )
            short.append([item["paid"], blocker, *current])
        require(
            sum(x[0] for x in short) == row["paid"][label]
            and changed == row["changed"][label]
            and sum(x["switches"] for x in values) == row["switches"]
            and sum(x[1] is not None for x in short) == row["rejections"],
            "run totals",
        )
        methods[label] = short
    return dict(
        mixture=row["mix"],
        size=row["size"],
        seed=int(name.rsplit("-", 1)[1]),
        cohort=row["cohort"],
        steps=steps,
        votes=methods,
    )


def bundle(report, receipts):
    plan, expected = design()
    rows = report["runs"]
    require(
        len(rows) == len(expected)
        and {r["run"] for r in rows} == set(expected)
        and report["coverage"] is True
        and plain(report["orders"]) == plain(plan["orders"]),
        "incomplete report",
    )
    for key, stats in summarize(rows).items():
        require(plain(stats) == plain(report[key]), "changed panel aggregate " + key)
    runs = []
    for row in rows:
        name = row["run"]
        require(row["cohort"] == plan["sources"][row["mix"]]["cohort"], "cohort")
        receipt = read(receipts / (name + ".json.gz"))
        runs.append(pack(row, receipt, plan["orders"], expected[name]))
    result = {
        k: report[k]
        for k in ("orders", "interval", "primary", "economics", "headroom", "retrospective")
    }
    return dict(**result, runs=runs)


def render(data, template):
    require(template.count(MARKER) == 1, "asset token")
    return template.replace(MARKER, plain(data).replace("<", r"\u003c"))


def main():
    from scripts.shift_figure import svg

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("receipts", type=Path)
    p.add_argument("html", type=Path)
    p.add_argument("figure", type=Path)
    args = p.parse_args()
    report = json.loads(args.report.read_bytes(), object_pairs_hook=unique_fields)
    page = render(bundle(report, args.receipts), TEMPLATE.read_text(encoding="utf-8"))
    figure = svg(report).rstrip() + "\n"
    for out, content in ((args.html, page), (args.figure, figure)):
        with out.open("x", encoding="utf8", newline="\n") as f:
            f.write(content)
    print("Exported all five order receipts for every smaller-model offer.")


if __name__ == "__main__":
    main()
