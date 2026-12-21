"""Paired, equal-run comparisons for the frozen task-order study."""

from math import fsum
from random import Random
from statistics import fmean, quantiles

METHODS = ("small", "large", "greedy", "trained")


def paired(rows, other="large"):
    if not rows or other not in METHODS or other == "trained":
        raise ValueError("need runs and one of the three controls")
    saved = [r["paid"][other] - r["paid"]["trained"] for r in rows]
    changes = [d / r["paid"][other] for r, d in zip(rows, saved, strict=True)]
    total = {m: sum(r["paid"][m] for r in rows) for m in METHODS}
    low = min(range(len(rows)), key=lambda i: (changes[i], rows[i]["run"]))
    return dict(
        runs=len(rows),
        offers=sum(r["offers"] for r in rows),
        rejections=sum(r["rejections"] for r in rows),
        paid=total,
        saved=sum(saved),
        wins=sum(d > 0 for d in saved),
        ties=saved.count(0),
        losses=sum(d < 0 for d in saved),
        mean=fmean(changes),
        pooled=sum(saved) / total[other],
        changed=sum(r["changed"][other] for r in rows),
        worst=rows[low]["run"],
        worst_share=changes[low],
    )


def interval(values):
    """Descriptive paired resampling. Supply one saving per run in name order."""
    n = len(values)
    if n < 2:
        raise ValueError("need two runs for an interval")
    randrange = Random(47519).randrange
    samples = [
        fsum(values[randrange(n)] for _ in range(n)) / n for _ in range(10_000)
    ]
    q = quantiles(samples, n=40, method="inclusive")
    return [q[0], q[-1]]


def summarize(rows):
    """Call only after every receipt is verified on an identical offer path."""
    rows = sorted(rows, key=lambda r: r["run"])
    if len({r["run"] for r in rows}) != len(rows):
        raise ValueError("duplicate transfer run")
    for r in rows:
        r["delta"] = r["paid"]["large"] - r["paid"]["trained"]
        r["share"] = r["delta"] / r["paid"]["large"]
    mixtures = sorted({r["mix"] for r in rows})
    sizes = sorted({r["size"] for r in rows})
    band = interval([r["share"] for r in rows]) if len(rows) >= 2 else None
    return dict(
        runs=rows,
        primary=paired(rows),
        small=paired(rows, "small"),
        greedy=paired(rows, "greedy"),
        interval=band,
        material=bool(len(rows) >= 15 and len(mixtures) == 3 and len(sizes) == 2 and band[0] > 0.02),
        mixtures={m: paired([r for r in rows if r["mix"] == m]) for m in mixtures},
        sizes={s: paired([r for r in rows if r["size"] == s]) for s in sizes},
        omit={m: paired([r for r in rows if r["mix"] != m]) for m in mixtures if len(mixtures)>1},
    )
