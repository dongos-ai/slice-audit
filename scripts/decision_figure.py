"""Draw paired savings for the incumbent study from its per-run score bills."""

import argparse
import csv
from dataclasses import dataclass
from html import escape
import json
from math import isclose
from pathlib import Path
from statistics import fmean

INK, MUTED, RULE = "#112b2a", "#45625d", "#cad7d1"
GREEN, CLAY, BLUE = "#08765e", "#c56b3d", "#3866ae"
SIZES = ("750M", "1B")
POLICIES = ("shared", "fresh", "limited", "oracle_shared", "oracle_fresh")


@dataclass(frozen=True)
class Run:
    name: str
    size: str
    shared: float
    limited: float
    forced: float


def read_runs(folder):
    """Use ratios of total bills over the same 32 draws, then weight runs equally."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    with (folder / "runs.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 18 or summary["runs"] != 18 or len({r["run"] for r in rows}) != 18:
        raise ValueError("Expected 18 distinct training runs")
    for policy in POLICIES:
        bills = [int(r[policy]) for r in rows]
        totals = summary["policies"][policy]
        if min(bills) <= 0 or sum(bills) != totals["paid"] or totals["paths"] != 32 * len(rows):
            raise ValueError(f"Inconsistent score bills for {policy}")
    runs = []
    for r in rows:
        fresh = int(r["fresh"])
        runs.append(
            Run(
                r["run"],
                r["size"],
                1 - int(r["shared"]) / fresh,
                1 - int(r["limited"]) / fresh,
                1 - int(r["oracle_shared"]) / int(r["oracle_fresh"]),
            )
        )
    if any(sum(r.size == size for r in runs) != 9 for size in SIZES):
        raise ValueError("Expected nine runs at each model size")
    for key, field in (("live", "shared"), ("forced", "forced")):
        if not isclose(fmean(getattr(r, field) for r in runs), summary[key]["mean"], abs_tol=1e-12):
            raise ValueError(f"Inconsistent mean for {key}")
    return sorted(runs, key=lambda r: (SIZES.index(r.size), r.shared, r.name))


def signed(value):
    return f"{value:+.3%}".replace("-", "−")


def figure(folder):
    runs = read_runs(folder)
    shared = signed(fmean(r.shared for r in runs))
    limited = signed(fmean(r.limited for r in runs))
    forced = signed(fmean(r.forced for r in runs))
    title = "The cost of guarding against one extra message"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 364" '
        'role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        '<desc id="desc">One column per training run in order of shared savings within size. '
        f"Circles show shared order ({shared} mean), squares the same order with an "
        f"11-bit safeguard ({limited}). Negative savings mean extra scores. "
        f"When census decisions set both paths, shared saves {forced} relative to fresh.</desc>",
        '<rect width="760" height="364" fill="#f6f7f3"/>',
        f'<g font-family="Arial, Helvetica, sans-serif" fill="{INK}">',
    ]
    add = parts.append

    def label(x, y, text, size=14, color=MUTED, anchor="start", bold=False):
        weight = ' font-weight="bold"' if bold else ""
        add(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}"{weight}>{escape(text)}</text>'
        )

    label(22, 34, title, 25, INK, bold=True)
    label(
        22,
        59,
        "Paid scores saved vs. a fresh question order at each offer   ·   32 replays per run",
        15,
    )
    # Both marks share the same zero line and linear scale, including the lower tail.
    zero, scale = 175, 370
    for tick in (20, 10, 0, -10, -20):
        y = zero - scale * tick // 100
        text = f"{tick:+d}%".replace("-", "−") if tick else "Fresh"
        label(63, y + 5, text, 14, MUTED if tick else INK, "end", not tick)
        if tick:
            add(f'<path d="M74 {y}H503" stroke="{RULE}"/>')
    add(f'<path d="M288 89V282" stroke="{RULE}" stroke-dasharray="3 4"/>')
    for i, run in enumerate(runs):
        group, index = divmod(i, 9)
        x = 89 + group * 223 + index * 22
        top, bottom = zero - scale * run.shared, zero - scale * run.limited
        if not 89 <= top < zero - 5 or not zero + 5 < bottom <= 282:
            raise ValueError(f"Update the paired plot layout for {run.name}")
        name = escape(run.name)
        add(f'<g data-run="{name}">')
        add(
            f"<title>{name} · shared {signed(run.shared)} · safeguard {signed(run.limited)}</title>"
        )
        add(f'<path d="M{x} {zero}V{top:.3f}" stroke="{GREEN}" stroke-width="5"/>')
        add(f'<circle cx="{x}" cy="{top:.3f}" r="5" fill="{GREEN}"/>')
        add(f'<path d="M{x} {zero}V{bottom:.3f}" stroke="{CLAY}" stroke-width="5"/>')
        add(f'<rect x="{x - 5}" y="{bottom - 5:.3f}" width="10" height="10" fill="{CLAY}"/>')
        add("</g>")
    add(f'<path d="M74 {zero}H503" stroke="{INK}" stroke-width="1.5"/>')
    for i, size in enumerate(SIZES):
        label(177 + 223 * i, 302, f"{size} parameters", 15, INK, "middle", True)

    # The same two symbols work on monochrome printouts. Census is a separate control.
    add('<rect x="524" y="80" width="214" height="230" rx="7" fill="white"/>')
    label(542, 104, "Mean across 18 runs", 15, INK, bold=True)
    add(f'<circle cx="548" cy="128" r="5" fill="{GREEN}"/>')
    label(563, 133, "Shared order", 15, INK)
    label(563, 161, shared, 26, GREEN, bold=True)
    add(f'<rect x="543" y="181" width="10" height="10" fill="{CLAY}"/>')
    label(563, 191, "11-bit safeguard", 15, INK)
    label(563, 219, limited, 26, "#9c4827", bold=True)
    add(f'<path d="M542 237H720" stroke="{RULE}"/>')
    label(542, 261, "Shared on census path", 15, INK)
    label(542, 290, forced, 24, BLUE, bold=True)
    add(f'<path d="M22 319H738" stroke="{RULE}"/>')
    label(
        22,
        345,
        "Each column is a run. The safeguard covers one 11-bit message after the first offer. None was sent.",
    )
    parts.extend(("</g>", "</svg>"))
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing runs.csv and summary.json")
    folder = parser.parse_args().folder
    (folder / "figure.svg").write_text(figure(folder), encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
