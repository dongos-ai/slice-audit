"""Paired Record costs on smaller models, conditional on the fixed histories.

The primary statistic weights mixtures equally, then runs equally in each.
Absolute acquisition costs instead apply once to the whole observed workload.
Archive identities, coverage and per-offer correctness are upstream checks.
"""

from collections import defaultdict
from fractions import Fraction
from math import lcm
from random import Random


METHODS = ("large", "small", "robust", "preserve", "trained")
FEE = 1_764_124
FLOOR = 1_672_648


def _validate(rows):
    seen, cohorts = set(), {}
    if not rows:
        raise ValueError("empty panel")
    for row in rows:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip() for k in ("run", "mix", "size", "cohort")
        ):
            raise ValueError("missing run identity")
        mix, cohort = row["mix"], row["cohort"]
        if row["run"] in seen or cohort not in ("fit", "transfer", "earlier"):
            raise ValueError("duplicate run or unexpected cohort")
        seen.add(row["run"])
        if cohorts.setdefault(mix, cohort) != cohort:
            raise ValueError("mixture crosses cohorts")
        paid, n, r = (row.get(k) for k in ("paid", "offers", "rejections"))
        if type(n) is not int or type(r) is not int or n < 1 or not 0 <= r <= n:
            raise ValueError("invalid offer counts")
        if (
            not isinstance(paid, dict)
            or set(paid) != set(METHODS)
            or any(type(value) is not int or value <= 0 for value in paid.values())
        ):
            raise ValueError("need five positive integer bills per run")


def _contrast(rows, method="robust", control="large"):
    changes = defaultdict(list)
    saved = []
    for row in rows:
        bill = row["paid"]
        delta = bill[control] - bill[method]
        saved.append(delta)
        changes[row["mix"]].append(Fraction(delta, bill[control]))
    means = {m: sum(values) / len(values) for m, values in sorted(changes.items())}
    total = {k: sum(r["paid"][k] for r in rows) for k in METHODS}
    stats = dict(
        runs=len(rows),
        n_mixtures=len(means),
        offers=sum(r["offers"] for r in rows),
        rejections=sum(r["rejections"] for r in rows),
        paid=total,
        wins=sum(d > 0 for d in saved),
        ties=saved.count(0),
        losses=sum(d < 0 for d in saved),
        saved=sum(saved),
        mean=float(sum(means.values()) / len(means)),
        pooled=sum(saved) / total[control],
    )
    return stats, means


def _interval(means, draws, seed):
    """Resample whole mixture contrasts. Keep the 2% comparison exact."""
    unit = lcm(*(x.denominator for x in means))
    values = [int(x * unit) for x in means]
    n, pick = len(values), Random(seed).randrange
    totals = sorted(sum(values[pick(n)] for _ in range(n)) for _ in range(draws))

    def quantile(k):
        i, rem = divmod((draws - 1) * k, 40)
        a, b = totals[i], totals[min(i + 1, draws - 1)]
        return Fraction(a * (40 - rem) + b * rem, 40 * n * unit)

    return quantile(1), quantile(39)


def summarize(rows, *, draws=10_000, seed=47520):
    """Return JSON-ready summaries. The interval alone cannot establish coverage."""
    if type(draws) is not int or draws < 1 or type(seed) is not int:
        raise ValueError("expected positive draw count and integer seed")
    rows = list(rows)
    _validate(rows)
    primary, means = _contrast(rows)
    low, high = _interval(list(means.values()), draws, seed)

    def groups(field):
        result = {}
        for name in sorted({r[field] for r in rows}):
            stats, local = _contrast([r for r in rows if r[field] == name])
            if field == "size":
                stats["means"] = {k: float(v) for k, v in local.items()}
            result[name] = stats
        return result

    others = [r for r in rows if r["cohort"] != "fit"]
    alternatives = {m: _contrast(rows, m)[0] for m in ("small", "preserve", "trained")}
    alternatives["trained_vs_robust"] = _contrast(rows, "trained", "robust")[0]
    gross = alternatives["trained_vs_robust"]["saved"]
    return dict(
        primary=primary,
        interval=[float(low), float(high)],
        above_2pct=low > Fraction(1, 50),
        mixtures=groups("mix"),
        cohorts=groups("cohort"),
        sizes=groups("size"),
        omit={m: _contrast([r for r in rows if r["mix"] != m])[0] for m in means if len(means) > 1},
        excluding_fit=_contrast(others)[0] if others else None,
        alternatives=alternatives,
        economics=dict(
            gross=gross, fee=FEE, floor=FLOOR, net=gross - FEE, net_at_floor=gross - FLOOR
        ),
    )
