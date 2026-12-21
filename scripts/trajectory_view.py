"""Build a standalone trajectory explorer and a static plot of paired savings intervals."""

import argparse
import csv
import json
import math
from pathlib import Path


LABELS = {
    "arc_challenge": "ARC Challenge",
    "arc_easy": "ARC Easy",
    "boolq": "BoolQ",
    "csqa": "CSQA",
    "openbookqa": "OpenBookQA",
    "piqa": "PIQA",
    "socialiqa": "Social IQa",
    "winogrande": "WinoGrande",
}
POLICIES = ("routed", "uniform", "fixed", "paired", "pooled")


def payload(folder):
    """Join by checkpoint identity. Keep counts and means, never item text."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    panel = summary["panel"]
    tasks = sorted(panel["tasks"])
    modes = {}
    events = {}
    runs = {}

    def read(name):
        with (folder / name).open(encoding="utf8", newline="") as f:
            for row in csv.DictReader(f):
                yield row

    def key(row):
        return (row["mode"], row["run"], int(row["ref"]), int(row["step"]))

    for mode in ("next", "anchor"):
        s = summary[mode]
        modes[mode] = dict(
            count=s["edges"],
            blocks=s["net_blocks"],
            retained=s["retention_blocks"],
            methods=s["methods"],
            claim=s["claim"]["substantial"],
            runs=[],
            cost={k: v["routed"] for k, v in s["costs"].items()},
        )

    for row in read("runs.csv"):
        if row["method"] != "routed":
            continue
        k = row["mode"], row["run"]
        run = runs.setdefault(
            k,
            dict(
                name=k[1],
                mix=row["mixture"],
                size=row["size"],
                seed=int(row["seed"]),
                cost={},
                steps=[],
            ),
        )
        if row["scenario"] in run["cost"]:
            raise ValueError("duplicate trajectory price")
        run["cost"][row["scenario"]] = [
            float(row["saving_vs_" + base]) for base in ("uniform", "fixed")
        ]

    for row in read("counterexamples.csv"):
        k = key(row)
        if k in events:
            raise ValueError("duplicate comparison")
        event = dict(
            a=k[2],
            b=k[3],
            block=row["truth"] == "block",
            keep=row["retention"] == "block",
            calls=[float(row[m + "_calls"]) for m in POLICIES],
            errors=[int(row[m + "_errors"]) for m in POLICIES],
            p95=[None] * len(POLICIES),
            tasks=[None] * len(tasks),
        )
        events[k] = event
        runs[k[:2]]["steps"].append(event)
    for row in read("edges.csv"):
        e = events[key(row)]
        j = POLICIES.index(row["method"])
        if (
            e["p95"][j] is not None
            or int(row["trials"]) != panel["repetitions"]
            or int(row["errors"]) != e["errors"][j]
            or int(row["calls"]) / int(row["trials"]) != e["calls"][j]
        ):
            raise ValueError("inconsistent audit aggregates")
        e["p95"][j] = int(row["p95"])
    for row in read("outcomes.csv"):
        e = events[key(row)]
        j = tasks.index(row["task"])
        if e["tasks"][j] is not None or panel["tasks"][tasks[j]] != int(row["n"]):
            raise ValueError("inconsistent task counts")
        e["tasks"][j] = [int(row[k]) for k in ("correct", "lost", "recovered")]
    for e in events.values():
        if None in e["tasks"] or None in e["p95"]:
            raise ValueError("incomplete comparison")
        if e["block"] != any(
            t[1] - t[2] > 3 * panel["tasks"][k] // 100
            for k, t in zip(tasks, e["tasks"], strict=True)
        ):
            raise ValueError("wrong gate")
    for (mode, _), run in runs.items():
        if not run["steps"] or run["cost"].keys() != modes[mode]["cost"].keys():
            raise ValueError("incomplete trajectory")
        run["steps"].sort(key=lambda e: e["b"])
        modes[mode]["runs"].append(run)
    for data in modes.values():
        data["runs"].sort(key=lambda r: (r["mix"], r["size"] == "1B", r["seed"]))
        if (
            len(data["runs"]) != panel["trajectories"]
            or sum(len(r["steps"]) for r in data["runs"]) != data["count"]
        ):
            raise ValueError("incomplete panel")
    return dict(
        panel=panel, modes=modes, tasks=[[LABELS.get(k, k), panel["tasks"][k]] for k in tasks]
    )


def figure(data):
    """Diverging point estimates and paired trajectory intervals on one shared axis."""
    modes = data["modes"]
    series = [
        ("Existing references", modes["next"]["cost"]["reused"]),
        ("Fresh references", modes["next"]["cost"]["cold"]),
        ("Blocks of five", modes["anchor"]["cost"]["cold"]),
        ("Continuous chain", modes["next"]["cost"]["chain"]),
    ]
    colors = ("#2456a9", "#a04518")
    bases = ("uniform", "fixed")
    ends = [v * 100 for _, s in series for b in bases for v in s["ci95_vs_" + b]]
    step = max(0.1, (max(*ends, 0) - min(*ends, 0)) / 5)
    unit = 10 ** math.floor(math.log10(step))
    step = min(i * unit for i in (1, 2, 2.5, 5, 10) if i * unit >= step)
    low = min(-1, math.floor(min(ends) / step))
    high = max(1, math.ceil(max(ends) / step))

    def x(value):
        return 314 + (value / step - low) * 470 / (high - low)

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 484" role="img" '
        'aria-labelledby="title desc">',
        '<title id="title">How reference scoring changes the cost of a routed audit</title>',
        '<desc id="desc">Positive savings mean fewer questions. Dots compare routing to '
        "anytime uniform sampling and squares compare it to six fixed looks.</desc>",
        '<rect width="1140" height="484" fill="#f8f9f6"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#112b2a">',
        '<text x="34" y="48" font-size="31" font-weight="700">How much does routing save?</text>',
        '<text x="34" y="81" font-size="18">Average reduction in questions scored, '
        "relative to each comparator. Higher is better.</text>",
    ]
    for i, (name, color) in enumerate(zip(("Anytime", "Six looks"), colors, strict=True)):
        parts.append(
            f'<text x="{909 + i * 122}" y="120" font-size="18" text-anchor="middle" '
            f'font-weight="bold" fill="{color}">{name}</text>'
        )
    for i in range(low, high + 1):
        a, color = x(i * step), "#627573" if i == 0 else "#d2dcd7"
        parts.append(
            f'<path d="M {a:.1f} 133 V 405" stroke="{color}"/>'
            f'<text x="{a:.1f}" y="120" fill="#445e59" text-anchor="middle" '
            f'font-size="16">{i * step:g}%</text>'
        )
    for j, (name, costs) in enumerate(series):
        y = 168 + j * 68
        parts.append(f'<text x="35" y="{y + 7}" font-size="20">{name}</text>')
        if j:
            parts.append(f'<path d="M 34 {y - 34} H 1100" stroke="#dce4de"/>')
        for i, (base, color) in enumerate(zip(bases, colors, strict=True)):
            val = costs["saving_vs_" + base]
            a, b = (x(v * 100) for v in costs["ci95_vs_" + base])
            cx, cy = x(100 * val), y + (2 * i - 1) * 10
            shape = (
                f'<circle cx="{cx:.1f}" cy="{cy}" r="6"/>'
                if i == 0
                else f'<rect x="{cx - 6:.1f}" y="{cy - 6}" width="12" height="12"/>'
            )
            parts.append(
                f'<g fill="{color}"><path d="M {a:.1f} {cy} H {b:.1f}" stroke="{color}" '
                f'stroke-width="4" stroke-linecap="round"/>{shape}'
                f'<text x="{909 + i * 122}" y="{y + 7}" font-size="20" text-anchor="middle" '
                f'font-weight="bold">{val:+.2%}</text></g>'
            )
    parts.append(
        f'<text x="35" y="441" font-size="17" fill="#445e59">'
        f"Each of {data['panel']['trajectories']} trajectories counts equally. "
        "Lines span descriptive 95% bootstrap intervals.</text>"
        '<text x="35" y="466" font-size="17" fill="#445e59">'
        "The chain completes every reference. Only the last checkpoint can save work."
        "</text></g></svg>"
    )
    return "\n".join(parts) + "\n"


def write(folder, dest):
    data = payload(folder)
    template = Path(__file__).with_name("trajectory.html").read_text(encoding="utf8")
    if template.count("__TRAJECTORIES__") != 1:
        raise ValueError("missing data insertion point")
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    dest.write_text(template.replace("__TRAJECTORIES__", encoded), encoding="utf8", newline="\n")
    (folder / "figure.svg").write_text(figure(data), encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.results, args.output)
