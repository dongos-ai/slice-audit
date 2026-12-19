"""Regenerate the README figure with standard Python."""

import csv
import json
from pathlib import Path
from statistics import mean
import sys
from html import escape

TITLES = {
    "broad-light": "General · 12 steps",
    "broad-medium": "General · 32 steps",
    "broad-long": "General · 100 steps",
    "locale-mixed": "One locale · 50%",
    "locale-heavy": "One locale · 90%",
    "locale-narrow": "One locale · 98%",
    "domain-mixed": "One domain · 25%",
    "domain-heavy": "One domain · 70%",
}


def figure(path):
    with (path / "updates.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    data = json.loads((path / "summary.json").read_text())
    a, b = (data["policies"][m]["mean_calls"] for m in ("focused", "uniform_gate"))
    ink, muted, focus, neutral = "#201f35", "#57576e", "#5c43c2", "#59657e"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 545" width="1080" height="545" role="img" aria-labelledby="title desc">',
        '<title id="title">Mean number of examples scored in each kind of update</title>',
        '<desc id="desc">Uniform auditing costs less for the two lightest general updates. Focused screening costs less on average for all other groups, especially long general updates.</desc>',
        '<rect width="1080" height="545" rx="15" fill="#fafaff"/>',
        '<g font-family="Segoe UI,Arial,sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def txt(x, y, t, sz=16, color=ink, w=400, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{sz}" fill="{color}" font-weight="{w}" text-anchor="{anchor}">{escape(str(t))}</text>'
        )

    def line(x1, y1, x2, y2, color, width=1):
        parts.append(
            f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    def x(calls):
        return 295 + calls * 0.052

    txt(31, 42, f"Focused auditing used {1 - a / b:.0%} fewer model calls on average", 29, ink, 650)
    txt(
        31,
        74,
        "It cost more for small general updates. Every candidate in those two groups passed the full check.",
        18,
        muted,
    )
    txt(31, 116, "Training mix", 16, muted, 600)
    txt(248, 116, "Blocked", 16, muted, 600, "middle")
    txt(295, 116, "Mean calls per audit", 16, muted, 600)
    txt(854, 116, "Uniform", 16, neutral, 600, "end")
    txt(968, 116, "Focused", 16, focus, 600, "end")
    txt(1048, 116, "Saved", 16, muted, 600, "end")
    line(31, 130, 1048, 130, "#d7d8e6")
    for tick in range(0, 9000, 2000):
        line(x(tick), 139, x(tick), 450, "#e1e2ef")
        txt(x(tick), 474, f"{tick:,}", 14, muted, 400, "middle")
    groups = []
    for key, title in TITLES.items():
        block = [row for row in rows if row["regime"] == key]
        if len(block) != 8:
            raise ValueError("incomplete update design")
        u, v = (
            mean(float(row[col + "_calls"]) for row in block) for col in ("uniform_gate", "focused")
        )
        groups.append((title, sum(r["truth"] == "block" for r in block), u, v))
    for i, (title, n, u, v) in enumerate(groups):
        y = 156 + 40 * i
        txt(31, y + 6, title, 17)
        txt(248, y + 6, f"{n}/8", 16, muted, 500, "middle")
        line(x(u), y, x(v), y, "#c4bbef" if u >= v else "#d99599", 5)
        parts.append(
            f'<circle cx="{x(u)}" cy="{y}" r="6" fill="white" stroke="{neutral}" stroke-width="2.5"/>'
        )
        parts.append(f'<circle cx="{x(v)}" cy="{y}" r="6.5" fill="{focus}"/>')
        txt(854, y + 6, f"{u:,.0f}", 17, neutral, 500, "end")
        txt(968, y + 6, f"{v:,.0f}", 17, focus, 650, "end")
        txt(
            1048,
            y + 6,
            f"{1 - v / u:.0%}".replace("-", "−"),
            16,
            "#047164" if v < u else "#a31a37",
            600,
            "end",
        )
    line(31, 489, 1048, 489, "#d7d8e6")
    txt(
        31,
        520,
        f"MASSIVE 1.1    /    {data['updates']} updates × {data['repeats']} random orders    /    {data['eligible']:,} eligible examples    /    1 false release for focused, 0 for uniform",
        16,
        muted,
        500,
    )
    parts.append("</g></svg>")
    (path / "figure.svg").write_text("\n".join(parts) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    figure(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results"))
