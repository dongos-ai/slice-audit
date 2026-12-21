"""Build a self-contained replay and its static figure from three exact examples."""

import argparse
from fractions import Fraction
import json
from math import comb
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import eleven_bits as w  # noqa: E402
from scripts import five_bits as f  # noqa: E402
from src.difference import audit_pair  # noqa: E402


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay(seed, bits, encode, decode, lower, *, loss_draw=None):
    """Collect the actual requests. Freeze the third model before audit two."""
    sampled = []

    def first(ids):
        sampled.extend(map(int, ids))
        return np.ones((2, len(ids)), dtype=bool)

    a = audit_pair([w.N], first, seed, den=w.DEN, batch=w.BATCH)
    require((a.outcome, a.reason, a.rounds, a.calls) == ("ship", "wealth", 4, 256), "first audit")
    require(len(sampled) == len(set(sampled)) == a.calls, "invalid sampled prefix")
    message = encode(sampled)
    errors = sorted(decode(message))
    require(0 <= message < 2**bits, "message outside alphabet")
    require(
        len(set(errors)) == len(errors) == w.K and 0 <= errors[0] <= errors[-1] < w.N,
        "wrong census loss",
    )
    overlap = {sampled[loss_draw - 1]} if loss_draw else set()
    require(set(errors).intersection(sampled) == overlap, "unexpected errors touched")
    answers = np.ones((2, w.N), dtype=bool)
    answers[1, errors] = False
    answers.flags.writeable = False
    queried = []

    def second(ids):
        queried.extend(map(int, ids))
        return answers[:, ids]

    b = audit_pair([w.N], second, seed, den=w.DEN, batch=w.BATCH)
    require(b == a and sampled == queried, "second audit changed")
    trace = f.trace(loss_draw)
    require(trace[-1][0] == b.calls, "wrong stopping round")
    return dict(
        bits=bits,
        seed=seed,
        message=message,
        errors=errors,
        sampled=sampled,
        rounds=[dict(count=n, stake=a, wealth=x) for n, a, x in trace],
        # Round lower bounds down so the displayed inequalities are valid.
        lower=f"{int(lower * 100_000) / 1000:.3f}%",
    )


def payload():
    require((w.N, w.K, w.BATCH, w.DEN) == (2048, 62, 64, 80), "unexpected protocol")
    trace = w.zero_path()
    threshold = w.DEN * w.SCALE
    require([end for end, _, _ in trace] == [64, 128, 192, 256], "unexpected stopping time")
    require(max(v for _, _, v in trace[:-1]) < threshold <= trace[-1][2], "wrong evidence")
    depth = trace[-1][0]
    require(trace == f.trace(), "zero-loss paths disagree")
    _, _, five = f.bound()
    seven, six = w.menu_bounds(depth)
    eleven = w.gap_tail(w.N, depth, w.K)
    fresh = Fraction(comb(w.N - w.K, depth), comb(w.N, depth))
    require(fresh < six < Fraction(2, w.DEN) < five < seven < eleven, "bounds changed")
    strata = replay(327, 5, f.least_sampled, f.error_ids, five, loss_draw=34)
    require((strata["message"], strata["sampled"][33]) == (3, 202), "stratum changed")
    menu = replay(26, 7, w.menu_message, w.menu_error_ids, seven)
    gap = replay(16, 11, w.longest_gap_start, w.error_ids, eleven)
    span = min((item - gap["message"]) % w.N for item in gap["sampled"])
    require((menu["message"], gap["message"], span) == (92, 2040, 66), "example changed")
    return dict(
        cases=[strata, menu, gap],
        scale=w.SCALE,
        limit=threshold,
        fresh=f"{float(fresh):.5%}",
        six=f"{float(six):.4%}",
    )


def figure(data):
    """Two 32-by-32 fields per case. Each mark is the original question ID."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 1260 562" '
        'aria-labelledby="title desc">',
        '<title id="title">All three sampled audits pass. All three censuses block.</title>',
        '<desc id="desc">An integer about the first sample selects a model with 62 errors. '
        "A five-bit group index gives one observed error, a seven-bit menu and an eleven-bit "
        "gap give zero. Each example gives a lower bound above the 2.5% budget.</desc>",
        '<defs><pattern id="cells" width="6" height="6" patternUnits="userSpaceOnUse">'
        '<rect x="1" y="1" width="4" height="4" rx="1" fill="#d5dfda"/></pattern></defs>',
        '<rect width="1260" height="562" fill="#f6f7f3"/>',
        '<g font-family="Arial,Helvetica,sans-serif" fill="#112b2a">',
        '<text x="26" y="32" font-size="15" font-weight="bold" fill="#006e58" '
        'letter-spacing="1.6">SLICE AUDIT  /  MATHEMATICAL EXAMPLES</text>',
        '<text x="26" y="79" font-size="37" font-weight="bold">'
        "All three sampled audits pass. The census blocks each one.</text>",
        '<text x="26" y="110" font-size="18">One number about the first sample selects '
        "the next model. The second audit repeats the same questions.</text>",
        '<path d="M20 130H1240 M424 147V465 M836 147V465 M20 478H1240" stroke="#bdcec6"/>',
    ]
    for case, left, label in zip(
        data["cases"], (20, 432, 844), ("Group", "Menu", "Gap"), strict=True
    ):
        bits, seed, message = case["bits"], case["seed"], case["message"]
        parts.extend(
            [
                f'<g data-bits="{bits}" transform="translate({left},0)">',
                f'<text y="166" font-size="23" font-weight="bold">{bits} bits · {label} '
                f'{message:,}</text><text x="396" y="166" text-anchor="end" '
                f'font-size="17" fill="#45625d">Seed {seed}</text>',
                '<text y="193" font-size="15" fill="#45625d">IDs 0–1,023</text>'
                '<text x="204" y="193" font-size="15" fill="#45625d">IDs 1,024–2,047</text>',
                '<g transform="translate(0,204)"><rect width="192" height="192" '
                'fill="url(#cells)"/><g transform="translate(204,0)">'
                '<rect width="192" height="192" fill="url(#cells)"/></g>',
            ]
        )
        overlap = set(case["sampled"]).intersection(case["errors"])
        for kind in ("sampled", "errors"):
            parts.append(f'<g data-kind="{kind}">')
            for item in case[kind]:
                half, offset = divmod(item, 1024)
                y, x = divmod(offset, 32)
                x, y = 204 * half + x * 6, y * 6
                if kind == "sampled":
                    mark = f'rect x="{x + 1}" y="{y + 1}" width="4" height="4" fill="#3866ae"'
                elif item in overlap:
                    mark = (
                        f'circle cx="{x + 3}" cy="{y + 3}" r="5" fill="#65257b" '
                        'stroke="white" stroke-width="1.5"'
                    )
                else:
                    mark = f'circle cx="{x + 3}" cy="{y + 3}" r="2.8" fill="#b2411e"'
                parts.append(f'<{mark} data-id="{item}"/>')
            parts.append("</g>")
        observed = "1 error seen in 256 · ID 202" if overlap else "0 errors seen in 256"
        parts.append(
            f'</g><text y="426" font-size="18">{observed}</text>'
            '<text y="455" font-size="18" fill="#973a1f" font-weight="bold">'
            f"False pass probability at least {case['lower']}</text></g>"
        )
    parts.extend(
        [
            '<rect x="26" y="497" width="14" height="14" fill="#3866ae"/>'
            '<circle cx="309" cy="504" r="8" fill="#65257b"/>'
            '<circle cx="572" cy="504" r="8" fill="#b2411e"/>'
            '<rect x="830" y="497" width="14" height="14" fill="#d5dfda"/>',
            '<g font-size="17"><text x="49" y="511">Sampled and correct</text>'
            '<text x="327" y="511">Sampled error</text>'
            '<text x="590" y="511">Unseen error</text>'
            '<text x="854" y="511">Other questions</text></g>',
            '<text x="26" y="544" font-size="17" fill="#45625d">'
            "Each model misses 62 of 2,048 questions. The budget with verdicts alone is 2.5%. "
            "The bounds count samples across all random orders.</text></g></svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def write(output):
    data = payload()
    template = Path(__file__).with_name("feedback.html").read_text(encoding="utf-8-sig")
    require(template.count("__FEEDBACK__") == 1, "missing payload insertion point")
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    folder = output.parent / "results" / "feedback"
    folder.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__FEEDBACK__", raw), encoding="utf8", newline="\n")
    (folder / "figure.svg").write_text(figure(data), encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write(parser.parse_args().output)
