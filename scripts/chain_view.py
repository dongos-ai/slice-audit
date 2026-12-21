"""Build the offline paired-chain explorer and its README illustration."""

import argparse
from base64 import b64decode, b64encode
from collections import defaultdict
import csv
from html import escape
import json
from math import isclose
from pathlib import Path
import struct


TASKS = {
    "arc_challenge": ("ARC Challenge", 1172),
    "arc_easy": ("ARC Easy", 2376),
    "boolq": ("BoolQ", 3270),
    "csqa": ("CSQA", 1221),
    "openbookqa": ("OpenBookQA", 500),
    "piqa": ("PIQA", 1838),
    "socialiqa": ("Social IQa", 1954),
    "winogrande": ("WinoGrande", 1267),
}
POLICIES = ("fresh", "shared")
N = sum(n for _, n in TASKS.values())
# Each task draws 64 at a time except for its final partial batch. One byte
# per depth stores its round count without loss. Only fresh reuse needs a
# separate value. Shared reuse follows exactly from the two adjacent depths.
RECORD = struct.Struct("<16BH")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def depths(record, offset):
    return [min(n, record[offset + i] * 64) for i, (_, n) in enumerate(TASKS.values())]


def middle(run, rep, checkpoint):
    """Return the union *at one interior model*, independently for each policy."""
    edges = len(run["steps"]) - 1
    check(0 < checkpoint < edges and 0 <= rep < run["reps"], "invalid interior checkpoint")
    raw = b64decode(run["data"], validate=True)
    start = RECORD.size * (rep * edges + checkpoint - 1)
    left = RECORD.unpack_from(raw, start)
    right = RECORD.unpack_from(raw, start + RECORD.size)
    result = {}
    for policy, offset in zip(POLICIES, (0, 8), strict=True):
        a, b = depths(left, offset), depths(right, offset)
        overlap = right[-1] if policy == "fresh" else sum(map(min, a, b))
        result[policy] = (sum(a), sum(b), overlap, sum(a) + sum(b) - overlap)
    return result


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def payload(folder):
    """Verify both ledgers and serialize just the statistics used by the page."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    reports = list(read(folder / "runs.csv"))
    grouped = defaultdict(dict)
    for r in read(folder / "decisions.csv"):
        key = (int(r["rep"]), int(r["edge"]), r["policy"])
        by_run = grouped[r["run"]]
        check(key not in by_run, "duplicate audit")
        by_run[key] = r
    check(len(reports) == len(grouped) == summary["overall"]["runs"] > 0, "wrong run count")
    check(set(grouped) == {r["run"] for r in reports}, "different trajectories")
    reps, extra = divmod(summary["charges"]["shared"]["chains"], len(reports))
    check(not extra and reps > 0, "unbalanced replication")
    totals = {p: defaultdict(int) for p in POLICIES}
    runs, cases, errors, replicas = [], [], [], []
    for index, report in enumerate(sorted(reports, key=lambda r: r["run"])):
        name = report["run"]
        rows = grouped.pop(name)
        edges = int(report["edges"])
        check(edges > 0 and len(rows) == edges * reps * 2, "incomplete audit ledger")
        steps = []
        encoded = bytearray()
        bills = {p: 0 for p in POLICIES}
        for rep in range(reps):
            previous = {p: [0] * len(TASKS) for p in POLICIES}
            start = bills.copy()
            first = len(cases)
            for edge in range(edges):
                counts, unions = [], []
                for policy in POLICIES:
                    row = rows.get((rep, edge, policy))
                    check(row is not None, "missing comparison")
                    ref, step = int(row["ref"]), int(row["step"])
                    if rep == 0 and policy == "fresh":
                        if edge == 0:
                            steps.append(ref)
                        steps.append(step)
                    check(
                        [ref, step] == steps[edge : edge + 2] and ref < step,
                        "changed checkpoint order",
                    )
                    check({row["decision"], row["truth"]} <= {"ship", "block"}, "invalid decision")
                    if row["decision"] != row["truth"]:
                        errors.append(
                            dict(
                                run=index,
                                rep=rep,
                                edge=edge,
                                policy=policy,
                                decision=row["decision"],
                                truth=row["truth"],
                                reason=row["reason"],
                            )
                        )
                        totals[policy][
                            "false_clear" if row["decision"] == "ship" else "false_block"
                        ] += 1
                    ds = [int(row[t]) for t in TASKS]
                    check(
                        all(
                            0 < d <= n and (d == n or d % 64 == 0)
                            for d, (_, n) in zip(ds, TASKS.values(), strict=True)
                        ),
                        "invalid depth",
                    )
                    counts.extend((d + 63) // 64 for d in ds)
                    a, b = sum(previous[policy]), sum(ds)
                    reuse = int(row["reuse"])
                    maximum = sum(map(min, previous[policy], ds))
                    minimum = sum(
                        max(0, x + y - n)
                        for x, y, (_, n) in zip(previous[policy], ds, TASKS.values(), strict=True)
                    )
                    check(minimum <= reuse <= maximum, "impossible prefix intersection")
                    if policy == "fresh":
                        fresh_reuse = reuse
                    else:
                        check(reuse == maximum, "shared prefixes disagree")
                    bill = 2 * b - reuse
                    check(
                        int(row["candidate"]) == b
                        and int(row["reference"]) == b - reuse
                        and int(row["paid"]) == bill,
                        "inconsistent paid union",
                    )
                    bills[policy] += bill
                    totals[policy]["paid"] += bill
                    totals[policy]["uncached"] += 2 * b
                    totals[policy]["loads"] += int(row["loads"])
                    unions.append(a + b - reuse)
                    previous[policy] = ds
                encoded.extend(RECORD.pack(*counts, fresh_reuse))
                if edge:
                    cases.append((unions[0] - unions[1], index, rep, edge))
            ratio = (bills["shared"] - start["shared"]) / (bills["fresh"] - start["fresh"])
            # Pair the least favorable full replay with its least favorable interior score.
            replicas.append((ratio, index, rep, min(cases[first:])[-1] if edges > 1 else None))
        for policy in POLICIES:
            check(isclose(bills[policy] / reps, float(report[policy])), "wrong trajectory bill")
        runs.append(
            dict(name=name, steps=steps, reps=reps, data=b64encode(encoded).decode("ascii"))
        )
    check(sum(len(r["steps"]) - 1 for r in runs) == summary["comparisons"], "missing edges")
    for policy in POLICIES:
        charges = summary["charges"][policy]
        check(all(charges[k] == v for k, v in totals[policy].items()), "changed cost totals")
        check(charges["chains"] == len(runs) * reps, "wrong chain count")
        check(charges["census"] == sum(len(r["steps"]) * N * reps for r in runs), "wrong census")
    check(cases, "no interior checkpoint to inspect")
    worst = max(replicas)
    check(
        isclose(worst[0], summary["worst_ratio"])
        and sum(ratio > 1 for ratio, *_ in replicas) == summary["overrun_reps"],
        "changed replay ratios",
    )
    for policy in POLICIES:
        for key in ("false_clear", "false_block"):
            check(totals[policy][key] == summary["charges"][policy][key], "changed error totals")
    cases.sort()
    select = {"median": cases[len(cases) // 2][1:], "least": cases[0][1:], "most": cases[-1][1:]}
    if worst[-1] is not None:
        select["weak"] = worst[1:]
    if errors:
        error = errors[0]
        steps = runs[error["run"]]["steps"]
        if len(steps) > 2:
            select["error"] = (error["run"], error["rep"], min(error["edge"] + 1, len(steps) - 2))
    return dict(
        summary=summary, runs=runs, select=select, errors=errors, tasks=list(TASKS.values())
    )


def figure(data):
    """Draw the middle example by signed cost difference, with exact paired totals."""
    r, rep, i = data["select"]["median"]
    run = data["runs"][r]
    values = middle(run, rep, i)
    result = data["summary"]["overall"]
    name = escape(run["name"])
    a, b, c = run["steps"][i - 1 : i + 2]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 448" role="img" '
        'aria-labelledby="title desc">',
        '<title id="title">One checkpoint serves two audits</title>',
        '<desc id="desc">A bar partitions paid scores by which audit used them. '
        "The common segment is paid once.</desc>",
        '<rect width="1120" height="448" fill="#f6f7f3"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#112b2a">',
        '<text x="36" y="51" font-weight="bold" font-size="32">One checkpoint, two audits</text>',
        f'<text x="36" y="85" font-size="18">{name}  ·  Replay {rep}  ·  '
        f"Steps {a:,} → {b:,} → {c:,}  ·  Scores paid at {b:,}</text>",
    ]
    colors = ("#3866ae", "#08765e", "#c56b3d")
    for x, color, label in zip(
        (36, 245, 493),
        colors,
        ("First audit only", "Used by both audits", "Second audit only"),
        strict=True,
    ):
        parts.append(
            f'<rect x="{x}" y="112" width="15" height="15" fill="{color}"/>'
            f'<text x="{x + 25}" y="126" font-size="17">{label}</text>'
        )
    for j, policy in enumerate(POLICIES):
        left, right, overlap, cost = values[policy]
        x, y = 196, 156 + j * 77
        parts.append(
            f'<text x="36" y="{y + 24}" font-size="20">{policy.title()} order</text>'
            f'<rect x="{x}" y="{y}" width="720" height="33" fill="#dde6e1"/>'
        )
        for count, color in zip((left - overlap, overlap, right - overlap), colors, strict=True):
            width = 720 * count / N
            parts.append(
                f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="33" fill="{color}"/>'
            )
            x += width
        parts.append(
            f'<text x="1084" y="{y + 25}" text-anchor="end" font-size="25" font-weight="bold">'
            f'{cost:,} paid</text><text x="196" y="{y + 56}" font-size="16" fill="#45625d">'
            f"{left:,} first + {right:,} second − {overlap:,} reused</text>"
        )
    parts.append(
        '<path d="M36 310 H1084" stroke="#c5d3cd"/>'
        '<text x="36" y="342" font-size="17" fill="#45625d">Example at the median '
        "difference across all interior checkpoints and replays. Both policies use a cache.</text>"
        f'<text x="36" y="383" font-size="22" font-weight="bold">Mean saving from shared '
        f"orders across {result['runs']} complete trajectories  ·  {result['mean']:.2%}</text>"
        f'<text x="36" y="415" font-size="17" fill="#45625d">Descriptive 95% interval '
        f"{result['lo']:.2%} to {result['hi']:.2%}. Each trajectory counts equally. "
        "One unit is one model scoring one question.</text></g></svg>"
    )
    return "\n".join(parts) + "\n"


def write(folder, output):
    data = payload(folder)
    template = Path(__file__).with_name("chain.html").read_text(encoding="utf-8-sig")
    check(template.count("__CHAINS__") == 1, "missing payload insertion point")
    body = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    output.write_text(template.replace("__CHAINS__", body), encoding="utf8", newline="\n")
    (folder / "figure.svg").write_text(figure(data), encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.results, args.output)
