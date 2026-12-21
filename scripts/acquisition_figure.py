"""Compare additional answers with the cost of learning every order's bill."""

import argparse
from html import escape
from pathlib import Path


INK, PURPLE, TEAL = "#1b203a", "#503bb3", "#006b68"
MUTED, RULE = "#47516f", "#d3d6e5"
LEFT, RIGHT = 256, 692
PANELS = (("fit", "Training"), ("test", "Transfer"))
LOGGERS = (("large", "Large first"), ("small", "Small first"))
SERIES = (("Bound", TEAL, 820), ("Batch", PURPLE, 926), ("Sweep", INK, 1036))


def _rows(purchases):
    """Validate the plotted slice without assuming which search costs less."""
    if set(purchases) != {"large", "small"} or any(
        set(group) != {"fit", "test"} for group in purchases.values()
    ):
        raise ValueError("expected two loggers and both histories")
    for panel, history in PANELS:
        for logger, label in LOGGERS:
            data = purchases[logger][panel]
            policies = data["policies"]
            total = data["all"]
            costs = data["floor"], policies["width-batch"]["extra"], policies["sweep"]["extra"]
            if (
                any(type(x) is not int for x in (*costs, total))
                or total <= 0
                or not 0 <= costs[0] <= min(costs[1:])
                or max(costs) > total
            ):
                raise ValueError(f"invalid acquisition costs for {panel} / {logger}")
            yield panel, logger, history, label, costs, total


def figure(purchases):
    """Render the verified ordering_view purchases packet as a standalone SVG."""
    rows = list(_rows(purchases))
    title = "How many more answers prove the cheapest order?"
    description = []
    for _, _, history, logger, costs, total in rows:
        bound, batch, sweep = costs
        description.append(
            f"{history}, {logger.lower()}. Lower bound {bound:,}, batch {batch:,}, "
            f"sweep {sweep:,}, all orders {total:,} additional answers."
        )
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="400" '
        'viewBox="0 0 1060 400" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{" ".join(description)}</desc>',
        '<rect width="1060" height="400" fill="white"/>',
        '<g font-family="Arial, Segoe UI, sans-serif" font-variant-numeric="tabular-nums">',
    ]
    add = lines.append

    def text(x, y, value, size=20, color=INK, weight=400, anchor="start"):
        add(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{escape(value)}</text>'
        )

    def mark(series, x, y, start):
        # Distinct vertical positions and endpoints keep equal values readable.
        color = SERIES[series][1]
        end = f"{x:.3f}"
        width = (7, 8, 2.5)[series]
        add(f'<path d="M{start} {y}H{end}" stroke="{color}" stroke-width="{width}"/>')
        if series == 1:
            add(f'<circle cx="{end}" cy="{y}" r="5.5" fill="{color}"/>')
        elif series == 2:
            add(f'<path d="M{end} {y - 5}l5 5-5 5-5-5Z" fill="{color}"/>')

    text(22, 35, title, 31, INK, 700)
    text(
        22,
        65,
        "Each row sets the additional answers needed to price every task order at 100%.",
        21,
        MUTED,
    )
    text(22, 107, "History", 19, MUTED, 700)
    text(130, 107, "Logger", 19, MUTED, 700)
    for pct in range(0, 101, 25):
        x = LEFT + (RIGHT - LEFT) * pct // 100
        text(x, 107, f"{pct}%", 18, MUTED, anchor="middle")
        add(f'<path d="M{x} 122V348" stroke="{RULE}" stroke-width="1.4"/>')
    for j, (name, color, edge) in enumerate(SERIES):
        mark(j, edge - 71, 100, edge - 89)
        text(edge, 107, name, 19, color, 700, "end")
    add(f'<path d="M22 121H1038M22 235H1038M22 349H1038" stroke="{RULE}" stroke-width="1.5"/>')

    for i, (panel, logger, history, label, costs, total) in enumerate(rows):
        y = 150 + i * 57
        add(f'<g data-panel="{panel}" data-logger="{logger}" data-all="{total}">')
        if i % 2 == 0:
            text(22, y + 35, history, 21, INK, 700)
        text(130, y + 7, label, 20)
        for j, ((name, color, edge), amount) in enumerate(zip(SERIES, costs, strict=True)):
            part = amount / total
            add(f'<g data-series="{name.lower()}" data-answers="{amount}">')
            mark(j, LEFT + (RIGHT - LEFT) * part, y + 13 * (j - 1), LEFT)
            text(edge, y + 7, f"{part:.2%}", 22, color, 700 if j == 1 else 400, "end")
            add("</g>")
        add("</g>")
    text(
        22,
        383,
        "Both searches prove the same order and bill. The lower bound may be unattainable.",
        20,
        MUTED,
    )
    lines.extend(("</g>", "</svg>"))
    return "\n".join(lines) + "\n"


def main(argv=None):
    from scripts.ordering_view import build

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    svg = figure(build(args.results)["purchases"])
    args.out.write_text(svg, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
