"""Adaptive release audit. Both sync and asynchronous scoring use one state machine."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .gate import Record, complete_array, error_bits
from .profile import decide
from .bounds import RISK_DEN, SHIP, BLOCK


@dataclass
class Cell:
    ids: np.ndarray
    drawn: int = 0
    wrong: int = 0

    def state(self):
        return (len(self.ids), self.drawn, self.wrong)

    def rate(self):
        # For scheduling only. The statistical test never treats this as a bound.
        return (self.wrong + 0.5) / (self.drawn + 1)

    def capacity(self):
        return len(self.ids) - self.drawn


def next_chunk(pair, batch):
    """Aim for Neyman allocation after an initial high-risk probe."""
    a, b = pair
    if a.drawn == 0 and a.capacity():
        return 0, min(a.capacity(), batch)
    if b.drawn == 0 and b.capacity():
        return 1, min(b.capacity(), batch)

    def need(cell):
        p = cell.rate()
        return (
            len(cell.ids) * (p * (1 - p)) ** 0.5 / (cell.drawn + batch / 2)
            if cell.capacity()
            else 0
        )

    j = int(need(b) > need(a))
    return j, min(pair[j].capacity(), batch)


def excess(pair, bad, pivot=None):
    # A lower, shrunk projection avoids pursuing every untouched low-risk half.
    if pivot is not None:
        a, b = pair
        lost = len(a.ids) * a.wrong / (a.drawn + 4)
        fixed = len(b.ids) * (b.drawn - b.wrong) / (b.drawn + 4)
        if not len(a.ids):
            return (len(b.ids) * b.wrong / (b.drawn + 4) - pivot) / (bad - pivot)
        if any(c.capacity() and c.drawn == 0 for c in pair):
            return 0.0
        return (lost - fixed) / (bad - pivot)
    estimate = sum(len(c.ids) * c.wrong / (c.drawn + 4) for c in pair)
    return estimate / bad


def audit_steps(
    sets,
    risk,
    seed,
    *,
    batch=32,
    rank=True,
    focus=True,
    detail=False,
    den=RISK_DEN,
    targets=None,
    baseline=None,
    pool=False,
    route=None,
    _priorities=None,
):
    """Yield indices once. Send one fixed error bit back per requested index."""
    batch, den = map(index, (batch, den))
    if _priorities is None:
        seed = index(seed)
    elif seed is not None:
        raise ValueError("ambiguous draw source")
    if batch < 1 or den < 2 or (seed is not None and seed < 0) or not sets:
        raise ValueError("invalid audit configuration")
    groups = len(sets)
    risk = complete_array(risk, dtype=float)
    sets = [complete_array(s) for s in sets]
    if (
        risk.ndim != 1
        or not np.isfinite(risk).all()
        or any(s.ndim != 1 or not s.size or s.dtype.kind not in "iu" for s in sets)
    ):
        raise ValueError("invalid cohorts or ranker")
    ids = np.concatenate(sets)
    if ids.min() < 0 or ids.max() >= len(risk) or len(np.unique(ids)) != len(ids):
        raise ValueError("invalid or overlapping row identities")
    if _priorities is not None:
        if _priorities.shape != risk.shape or _priorities.dtype.kind not in "iu":
            raise ValueError("invalid random priorities")
        if not np.array_equal(np.sort(_priorities), np.arange(len(risk))):
            raise ValueError("priorities are not a permutation")

    def shuffled(rows, group, cell):
        if _priorities is None:
            return np.random.default_rng([seed, group, cell]).permutation(rows)
        # Restricting one uniform permutation to disjoint cells produces
        # independent uniform relative orders, including for an empty cell.
        return rows[np.argsort(_priorities[rows])]

    targets = [len(s) // 20 + 1 for s in sets] if targets is None else list(map(index, targets))
    if len(targets) != groups or any(not 1 <= b <= len(s) for b, s in zip(targets, sets)):
        raise ValueError("invalid failure boundary")
    pivots = [None] * groups
    if baseline is not None:
        baseline = complete_array(baseline)
        if baseline.shape != risk.shape or baseline.dtype.kind != "b":
            raise ValueError("one reference success bit per item required")
        pivots = [len(s) - int(baseline[s].sum()) for s in sets]
        if any(p >= b for p, b in zip(pivots, targets)):
            raise ValueError("net error limit must exceed reference errors")
    if route is not None and (not pool or not 0 <= route <= 1):
        raise ValueError("routing needs pooled pilots and a threshold in [0,1]")
    pairs = []
    for g, s in enumerate(sets):
        split = len(s) // 5 if rank and route is None else 0
        if route is not None:
            pass  # uniform first batch, repartition only after hearing other tasks
        elif rank and baseline is not None:
            split = len(s) - pivots[g]
            s = np.concatenate((s[baseline[s]], s[~baseline[s]]))
        elif rank:
            s = s[np.argsort(-risk[s], kind="stable")]
        pairs.append([Cell(shuffled(rows, g, j)) for j, rows in enumerate((s[:split], s[split:]))])
    active = set(range(groups))
    prior = [None] * groups
    if pool and (not rank or baseline is None or groups < 2):
        raise ValueError("pooled pilot needs at least two paired tasks")
    calls = rounds = 0
    logs = []
    while active:
        choices = sorted(active)
        if focus:
            lead = max(choices, key=lambda g: excess(pairs[g], targets[g], pivots[g]))
            if excess(pairs[lead], targets[lead], pivots[lead]) >= 1.25:
                choices = [lead]
        batches = []
        for g in choices:
            j, size = next_chunk(pairs[g], batch)
            if size <= 0:
                raise ArithmeticError("exhausted cohort")
            c = pairs[g][j]
            batches.append((g, j, c.ids[c.drawn : c.drawn + size]))
        query = np.concatenate([s for _, _, s in batches])
        # Keep the position map private. A callback cannot alter the cohort order.
        answer = error_bits((yield query.copy()), query.shape)
        calls += len(query)
        rounds += 1
        offset = 0
        blocker = None
        if pool and rounds == 1 and route is None:
            if len(batches) != groups:
                raise ArithmeticError("pilot requires all tasks")
            counts = [(0, 0)] * groups
            pos = 0
            for g, j, rows in batches:
                if j == 0:
                    counts[g] = (len(rows), int(answer[pos : pos + len(rows)].sum()))
                pos += len(rows)
            prior = other_groups(counts)
        if route is not None and rounds == 1:
            if len(batches) != groups:
                raise ArithmeticError("routing needs a synchronized first draw")
            # Within task g only the *other* pilots may affect design selection.
            # Conditioning on g's group membership sequence preserves two
            # independent uniform permutations of correct and incorrect rows.
            counts = []
            flips = []
            pos = 0
            for g, j, rows in batches:
                ref = baseline[rows]
                responses = answer[pos : pos + len(rows)]
                counts.append((int(ref.sum()), int((ref & responses).sum())))
                flips.append(int((ref == responses).sum()))
                pos += len(rows)
            priors = other_groups(counts)
        for g, j, rows in batches:
            a, b = pairs[g]
            bits = answer[offset : offset + len(rows)]
            if (
                route is not None
                and rounds == 1
                and sum(flips) - flips[g] <= route * (len(query) - len(rows))
            ):
                prior[g] = priors[g]
                raw = b.ids
                was = baseline[raw]
                a = Cell(raw[was], *counts[g])
                b = Cell(raw[~was], len(rows) - a.drawn, int(bits.sum()) - a.wrong)
                pairs[g] = [a, b]
                j = -1  # the pilot crossed both strata
            else:
                c = pairs[g][j]
                c.wrong += int(bits.sum())
                c.drawn += len(rows)
            offset += len(rows)
            action = decide(a.state(), b.state(), targets[g], groups, den, pivots[g], prior[g])
            if detail:
                logs.append(
                    dict(
                        round=rounds,
                        group=g,
                        cell=j,
                        added=len(rows),
                        a=a.state(),
                        b=b.state(),
                        bad=targets[g],
                        action=action,
                        calls=calls,
                    )
                )
            if action == BLOCK and blocker is None:
                reason = "count" if a.wrong + b.wrong >= targets[g] else "profile"
                blocker = Record(BLOCK, calls, rounds, reason, g, logs)
            if action == SHIP:
                active.remove(g)
        if blocker is not None:
            return blocker
    return Record(SHIP, calls, rounds, "all_clear", -1, logs)


def other_groups(counts):
    """Freeze all priors from a single synchronized, disjoint first probe."""
    n = sum(c for c, _ in counts)
    hits = sum(h for _, h in counts)
    grid = (
        0,
        50,
        100,
        200,
        300,
        500,
        750,
        1000,
        1500,
        2000,
        2500,
        3000,
        4000,
        5000,
        6500,
        8000,
        10000,
    )
    return [
        min(grid, key=lambda q: abs(q * (n - c) - 10000 * (hits - h))) if n > c else None
        for c, h in counts
    ]


def race(sets, risk, ask, seed, **kwargs):
    runner = audit_steps(sets, risk, seed, **kwargs)
    ids = next(runner)
    while True:
        answer = ask(ids)
        try:
            ids = runner.send(answer)
        except StopIteration as done:
            return done.value


async def async_race(sets, risk, ask, seed, **kwargs):
    runner = audit_steps(sets, risk, seed, **kwargs)
    ids = next(runner)
    while True:
        answer = await ask(ids)
        try:
            ids = runner.send(answer)
        except StopIteration as done:
            return done.value
