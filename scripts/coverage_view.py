"""Build the coverage report demonstration from exact traces and per-run bills."""

import argparse
from collections import deque
import csv
import json
from math import isclose
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.group_overlap import overlap
from src.coverage import audit_coverage
from src.difference import _paired
from verify_restarts import summarize
from verify_trajectories import unique_fields

POLICIES = ("shared", "g8", "g32", "g128", "g512", "fresh")
LABELS = ("1", "8", "32", "128", "512", "Every item")
N, G, D = 2048, 32, 256
SEEDS = (519, 327, 813)


def check(value, reason):
    if not value:
        raise ValueError(reason)


def witness():
    """Illustrate one fixed menu and hold the first offer identical in both arms."""
    labels = tuple(i // 64 for i in range(N))
    records = []

    def disclose(words):
        records.append(words[0])

    def choose(old, verdicts):
        if not verdicts:
            return "another-perfect-model"
        return str(min(range(G), key=records[0][:D].count))

    calls = {}

    def score(name, ids):
        calls.setdefault(name, []).extend(map(int, ids))
        if name in ("reference", "another-perfect-model"):
            return np.ones(len(ids), dtype=bool)
        return (ids // 64 != int(name)) | (ids % 64 >= 62)

    result = audit_coverage(
        [N], "reference", 2, choose, score, groups=[labels], seeds=SEEDS, disclose=disclose
    )
    chosen = int(result[1].challenger)

    # Deliberately use a separate FIFO implementation to reconstruct the
    # hidden per-group ranks and both sequences for the illustration.
    def draw(seed):
        return np.random.default_rng([seed, 0]).permutation(N).tolist()

    private = draw(SEEDS[0])
    orders = []
    for i, word in enumerate(records):
        check(word == tuple(labels[j] for j in draw(SEEDS[i + 1])), "unexpected group word")
        queues = [deque() for _ in range(G)]
        for item in private:
            queues[labels[item]].append(item)
        orders.append([queues[g].popleft() for g in word])
    a, b = orders
    check(calls["reference"] == a[:D] and result[0].audit.outcome == "ship", "wrong first audit")
    check(calls[str(chosen)] == b[: result[1].audit.calls], "wrong second audit")

    def replay(order):
        def pair(ids):
            return np.stack(
                (np.ones_like(ids, dtype=bool), (ids // 64 != chosen) | (ids % 64 >= 62))
            )

        return _paired([N], pair, None, (np.array(order, dtype=np.int64),), den=80)

    bad = replay(a)
    good = replay(b)
    check(bad.outcome == "ship" and bad.calls == D, "illustrative miss changed")
    check(good == result[1].audit and good.outcome == "block", "corrected result changed")

    def stats(order, vote):
        prefix = order[:D]
        hit = set(prefix) & set(a[:D])
        group_counts = [sum(labels[j] == g for j in prefix) for g in range(G)]
        errors = [j for j in prefix if labels[j] == chosen and j % 64 < 62]
        hits = sum(map(min, group_counts, [records[0][:D].count(g) for g in range(G)]))
        check(len(hit) == hits and sum(group_counts) == D, "prefix reuse")
        return dict(
            counts=group_counts,
            hits=len(hit),
            errors=len(errors),
            calls=vote.calls,
            verdict=vote.outcome,
            items=[j for j in prefix if labels[j] == chosen],
        )

    return dict(chosen=chosen, old=stats(a, bad), renewed=stats(b, good))


def table(path, header):
    with path.open(encoding="utf8", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        check(rows.fieldnames == header.split(), f"{path.name} header")
        for row in rows:
            check(None not in row and all(row.values()), f"malformed {path.name} row")
            for key, value in row.items():
                if key not in ("run", "mixture", "size", "policy", "saving"):
                    number = int(value)
                    check(number >= 0 and str(number) == value, f"invalid {key}")
                    row[key] = number
            yield row


def rebuild(root):
    """Use the independent bootstrap on paired path totals in the published run order."""
    bills = list(table(root / "runs.csv", "run mixture size policy paid fresh saving"))
    check(len(bills) == 18 * len(POLICIES), "incomplete bills")
    fresh = {r["run"]: r["paid"] for r in bills if r["policy"] == "fresh"}
    check(len(fresh) == 18 and min(fresh.values()) > 0, "incomplete fresh panel")
    order = [(r["run"], r["mixture"], r["size"]) for r in bills if r["policy"] == "fresh"]
    for policy in POLICIES:
        rows = [r for r in bills if r["policy"] == policy]
        check(len(rows) == len({r["run"] for r in rows}) == 18, "duplicate or absent run")
        paired = [(r["run"], r["mixture"], r["size"]) for r in rows]
        check(paired == order, "run identity or order")
        check(all(r["fresh"] == fresh[r["run"]] for r in rows), "wrong fresh denominator")

    paths = {run: [] for run in fresh}
    seen, layout = set(), {}
    header = (
        "run rep policy offers census paid reuse false_clear false_block "
        "other_reference final oracle_final"
    )
    for row in table(root / "paths.csv", header):
        run, policy, rep = row["run"], row["policy"], row["rep"]
        key = run, policy, rep
        check(
            run in fresh and policy in POLICIES and rep < 32 and key not in seen,
            "unexpected path",
        )
        seen.add(key)
        shape = row["offers"], row["census"], row["oracle_final"]
        check(min(shape) > 0 and layout.setdefault(run, shape) == shape, "inconsistent path panel")
        check(
            row["paid"] > 0
            and row["reuse"] <= row["paid"]
            and row["false_clear"] + row["false_block"] <= row["offers"]
            and row["other_reference"] <= row["offers"],
            "invalid path counts",
        )
        paths[run].append(row)
    check(len(seen) == len(bills) * 32, "missing paths")
    runs = [(run, mix, size, layout[run][0] + 1, paths[run]) for run, mix, size in order]
    details, summary = summarize(runs, POLICIES)
    check(summary["offers"] == 500, "path offer count")
    published = {(r["run"], r["policy"]): r for r in bills}
    for r in details:
        stored = published[r["run"], r["policy"]]
        check(r["paid"] == stored["paid"] and r["fresh"] == stored["fresh"], "path billing")
        check(r["saving"] == float(stored["saving"]), "run saving")
    return summary["policies"]


def evidence(root):
    """Render only independently rebuilt costs, intervals and error counts."""
    summary = json.loads(
        (root / "summary.json").read_text(encoding="utf8"), object_pairs_hook=unique_fields
    )
    panel = dict(runs=18, offers=500, checkpoints=518)
    check(isinstance(summary, dict), "panel")
    check(all(type(summary.get(k)) is int and summary[k] == v for k, v in panel.items()), "panel")
    policies = summary.get("policies")
    check(isinstance(policies, dict) and set(policies) == set(POLICIES), "policies")
    rebuilt = rebuild(root)
    out = []
    for name, label, g in zip(POLICIES, LABELS, (1, 8, 32, 128, 512, N), strict=True):
        r = rebuilt[name]
        reported = policies[name]
        check(isinstance(reported, dict) and reported.keys() == r.keys(), "policy fields")
        for key, expected in r.items():
            value = reported[key]
            if type(expected) is int:
                check(type(value) is int and value == expected, f"{name} billing or errors: {key}")
            else:
                check(
                    type(value) is float and isclose(value, expected, rel_tol=0, abs_tol=1e-12),
                    f"{name} contrast: {key}",
                )
        hits = float(overlap([N // g] * g, D, D))
        out.append(dict(name=label, hits=hits, **r))
    return out


def figure(data):
    """A constructed order and a measured cost curve share no statistical units."""
    example, rows = data["example"], data["rows"]
    chosen = example["chosen"]
    ink, muted, green, rust, line = "#112b2a", "#45625d", "#08765e", "#a44019", "#c5d4ce"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 440" role="img" aria-labelledby="h d">',
        '<title id="h">Retain the order within each group and change the group positions</title>',
        '<desc id="d">Left, a constructed coverage change. Right, the paid saving per partition on the incumbent panel. Bars are descriptive whole-run intervals.</desc>',
        '<rect width="1120" height="440" fill="#f6f7f3"/>',
        f'<g fill="{ink}" font-family="Arial,Helvetica,sans-serif">',
    ]

    def text(x, y, value, size=18, color=ink, bold=False, align="start"):
        weight = 700 if bold else 400
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-weight="{weight}" font-size="{size}" fill="{color}">{value}</text>'
        )

    def path(d, stroke=line, width=1):
        svg.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}"/>')

    text(28, 39, "First 256 planned positions", 26, bold=True)
    text(28, 70, "Constructed example  ·  count by group", 18, muted)
    path("M536 22V415")
    top = max(max(example[k]["counts"]) for k in ("old", "renewed"))
    for j, (key, label) in enumerate(
        (("old", "Reuse the full order"), ("renewed", "Refresh group positions"))
    ):
        y = 217 + j * 158
        a = example[key]
        text(28, y - 108, label, 19, bold=True)
        text(508, y - 108, f"Group {chosen}  ·  {a['counts'][chosen]} slots", 18, rust, True, "end")
        path(f"M28 {y}H508")
        for i, m in enumerate(a["counts"]):
            h = 90 * m / top
            color = rust if i == chosen else green if j else "#799591"
            svg.append(
                f'<rect x="{30 + 15 * i}" y="{y - h:.3f}" width="11" height="{h:.3f}" fill="{color}"/>'
            )
    text(28, 411, "0", 16, muted)
    text(508, 411, "31", 16, muted, False, "end")
    text(268, 411, "Group index", 16, muted, False, "middle")
    text(564, 39, "Saving vs fresh orders", 26, bold=True)
    text(564, 70, "Mean and 95% interval  ·  18 training runs", 18, muted)
    a = min(0, min(r["lo"] for r in rows))
    b = max(0.01, max(r["hi"] for r in rows))

    def x(v):
        return round(697 + (v - a) / (b - a) * 280, 2)

    path(f"M{x(0)} 91V372", "#819791", 1.6)
    for j, r in enumerate(rows):
        y = 117 + j * 46
        color = green if j == 2 else ink
        text(564, y + 6, r["name"], 18, color, j == 2)
        path(f"M{x(r['lo'])} {y}H{x(r['hi'])}", color, 3)
        svg.append(f'<circle cx="{x(r["mean"])}" cy="{y}" r="7" fill="{color}"/>')
        text(1091, y + 6, f"{r['mean']:.2%}", 20, color, True, "end")
    text(564, 411, "Groups per task, capped at the number of items", 17, muted)
    return "\n".join([*svg, "</g></svg>"]) + "\n"


def write(root, dest):
    data = dict(example=witness(), rows=evidence(root))
    body = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    token = "__COVERAGE_DATA__"
    check(body.count(token) == 1, "missing data slot")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    dest.write_text(body.replace(token, payload), encoding="utf8", newline="\n")
    (root / "figure.svg").write_text(figure(data), encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    write(args.root, args.dest)
