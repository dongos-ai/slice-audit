"""Render verified SHIFT savings and run counts without reading any study files."""

from math import ceil, floor, isfinite, log10


SIZES = ("4M", "20M", "60M", "90M", "150M", "300M", "530M")
COUNTS = ("wins", "ties", "losses")
INK, PURPLE, TEAL = "#1b203a", "#503bb3", "#006b68"
MUTED, RULE = "#47516f", "#d3d6e5"
LEFT, RIGHT = 142, 674


def _ticks(values):
    """Even percentage-point ticks spanning zero and the design threshold."""
    low, high = min(0, *values), max(2, *values)
    raw = (high - low) / 5
    unit = 10 ** floor(log10(raw))
    step = next(n * unit for n in (1, 2, 2.5, 5, 10) if n * unit >= raw)
    return [i * step for i in range(floor(low / step), ceil(high / step) + 1)]


def _pct(points):
    if points == 0:
        return "0.00%"
    if 0 < abs(points - 2) < 0.005:
        return f"{points:.4f}%"
    number = f"{points:.1g}" if abs(points) < 0.005 else f"{points:.2f}"
    return number.replace("-", "−") + "%"


def svg(report):
    """Plot each size's mixture-weighted mean and the overall bootstrap interval."""
    if set(report["sizes"]) != set(SIZES):
        raise ValueError("expected all seven model sizes")
    rows = [(s, report["sizes"][s]) for s in SIZES] + [("Overall", report["primary"])]
    low, high = report["interval"]
    values = [r["mean"] for _, r in rows] + [low, high]
    if any(type(x) not in (int, float) or not isfinite(x) or x > 1 for x in values) or low > high:
        raise ValueError("invalid fractional saving or interval")
    for _, row in rows:
        counts = [row[k] for k in COUNTS]
        if any(type(n) is not int or n < 0 for n in counts) or not sum(counts):
            raise ValueError("invalid run counts")
    if any(sum(r[k] for _, r in rows[:-1]) != report["primary"][k] for k in COUNTS):
        raise ValueError("overall counts disagree with model sizes")

    ticks = _ticks([100 * v for v in values])

    def x(points):
        return round(LEFT + (points - ticks[0]) * (RIGHT - LEFT) / (ticks[-1] - ticks[0]), 3)

    title = "Answers saved by Robust versus Large"
    note = "Each mixture has equal weight. A win means Robust used fewer answers on one run."
    interval = f"95% mixture bootstrap interval {_pct(100 * low)} to {_pct(100 * high)}."
    details = " ".join(
        f"{size} {_pct(100 * row['mean'])}, {row['wins']} wins, "
        f"{row['ties']} ties, {row['losses']} losses."
        for size, row in rows
    )
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="476" '
        'viewBox="0 0 1060 476" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{note} {details} {interval} The lower endpoint must exceed 2%.</desc>',
        '<rect width="1060" height="476" fill="white"/>',
        '<rect x="12" y="371" width="1036" height="56" rx="8" fill="#eaf6f4"/>',
        '<g font-family="Arial, Segoe UI, sans-serif" font-variant-numeric="tabular-nums">',
    ]
    add = parts.append

    def text(cx, y, value, size=21, color=INK, weight=400, anchor="start"):
        add(
            f'<text x="{cx}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{value}</text>'
        )

    text(22, 35, title, 31, INK, 700)
    text(22, 65, note, 21, MUTED)
    add(f'<path d="M833 26h44" stroke="{TEAL}" stroke-width="3" stroke-dasharray="6 5"/>')
    text(889, 33, "2% threshold", 21, TEAL, 700)
    text(22, 103, "Size", 19, MUTED, 700)
    text(812, 103, "Mean", 19, MUTED, 700, "end")
    columns = (873, 945, 1010)
    for cx, key in zip(columns, COUNTS, strict=True):
        text(cx, 103, key.title(), 19, MUTED, 700, "middle")
    add(f'<path d="M22 116H1038" stroke="{RULE}" stroke-width="1.5"/>')
    for tick in ticks:
        cx = x(tick)
        text(cx, 103, f"{tick:g}%".replace("-", "−"), 18, MUTED, anchor="middle")
        if tick != 2:
            color = RULE if tick else MUTED
            add(f'<path d="M{cx} 116V420" stroke="{color}" stroke-width="1.5"/>')
    add(f'<path d="M{x(2)} 116V420" stroke="{TEAL}" stroke-width="2.5" stroke-dasharray="6 5"/>')

    for i, (size, row) in enumerate(rows):
        overall = size == "Overall"
        y = 399 if overall else 139 + i * 35
        points = 100 * row["mean"]
        color = TEAL if overall else PURPLE if points >= 0 else INK
        cx = x(points)
        add(f'<g data-size="{size}">')
        text(22, y + 7, size, 22, TEAL if overall else INK, 700)
        if overall:
            a, b = x(100 * low), x(100 * high)
            add(
                f'<path d="M{a} {y}H{b}M{a} {y-9}v18M{b} {y-9}v18" '
                f'stroke="{TEAL}" stroke-width="4"/>'
            )
        else:
            add(f'<path d="M{x(0)} {y}H{cx}" stroke="{color}" stroke-width="8"/>')
        add(f'<circle cx="{cx}" cy="{y}" r="7.5" fill="{color}"/>')
        text(812, y + 7, _pct(points), 22, color, 700, "end")
        for c, key in zip(columns, COUNTS, strict=True):
            text(c, y + 7, row[key], 21, INK, 700 if overall else 400, "middle")
        add("</g>")
    text(22, 459, interval + " The lower endpoint must exceed 2%.", 20, MUTED)
    parts.extend(("</g>", "</svg>"))
    return "\n".join(parts) + "\n"
