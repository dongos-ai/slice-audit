"""Independent reconstruction of one ARC draw from deposited answers and margins.

Net accuracy shares the DataDecide verifier's scored-reference tests. Retention
only buys reference hits. Its focused arm takes a deterministic prefix before
shuffling the remainder, and its ranked arm uses a different profile mixture.
"""

from functools import lru_cache
from itertools import accumulate, pairwise

from scripts.fixed_replay import LOOKS, SPEND, _critical, fixed
from scripts.profile_oracle import _boundary
from scripts.scale_schedule import Stratum
from scripts.trajectory_replay import allocation, profile, shuffle, ways
from verify_trajectories import pcg_words, require

POLICIES = {
    "net": ("fixed", "uniform", "paired", "pooled", "routed"),
    "retention": ("fixed", "focused", "uniform", "ranked"),
}


class _Answers(bytes):
    """Count each indexed read, including the rest of a decisive round."""

    def __init__(self, hits):
        self.ids = []

    def __getitem__(self, q):
        require(type(q) is int and 0 <= q < len(self), "ARC replay question ID")
        self.ids.append(q)
        return super().__getitem__(q)


def _net(tasks, prior, current, method, seed):
    if method == "fixed":
        orders = [shuffle(pcg_words(seed, g), ids) for g, ids in enumerate(tasks)]
        return fixed(orders, prior, current)
    # Paired methods have two independent orders. Routed starts with one
    # permutation and may split it after the other task's pilot.
    orders, splits = [], []
    for g, ids in enumerate(tasks):
        if method in ("paired", "pooled"):
            split = (
                shuffle(pcg_words(seed, g, 0), (q for q in ids if prior[q])),
                shuffle(pcg_words(seed, g, 1), (q for q in ids if not prior[q])),
            )
            orders.append(ids)
        else:
            order = shuffle(pcg_words(seed, g, 1), ids)
            orders.append(order)
            split = ([q for q in order if prior[q]], [q for q in order if not prior[q]])
        splits.append(split)
    return profile(orders, splits, prior, current, method)


def _looks(tasks, limits, current, focused, seed):
    """After buying a ranked prefix, condition on it and test only the suffix."""
    rounds = 0
    targets = limits.copy()
    start = [0] * len(tasks)
    if focused:
        def buy(g):
            chunk = tasks[g][start[g]:start[g] + 128]
            start[g] += len(chunk)
            targets[g] -= sum(not current[q] for q in chunk)
            return bool(chunk)

        for g in range(len(tasks)):
            buy(g)
        rounds = 1
        lead = max(range(len(tasks)), key=lambda g: (limits[g] - targets[g]) / limits[g])
        if 10 * (limits[lead] - targets[lead]) >= 3 * limits[lead]:
            for _ in range(4):
                if targets[lead] <= 0 or not buy(lead):
                    break
                rounds += 1
        if targets[lead] <= 0:
            return rounds, "block", "count"
    cells = [
        Stratum(shuffle(pcg_words(seed, g), t[start[g]:])) for g, t in enumerate(tasks)
    ]
    active = [g for g, c in enumerate(cells) if len(c.order) >= targets[g]]
    for depth in (*LOOKS, max(map(len, tasks))):
        if not active:
            break
        for g in active:
            cells[g].take(depth - cells[g].asked, current)
        rounds += 1
        keep = []
        for g in active:
            n, m, x = cells[g].state()
            k = targets[g]
            if x >= k:
                return rounds, "block", "count"
            if x + n - m < k or m - x >= _critical(n, n - k, m, SPEND):
                continue
            if x >= _critical(n, k - 1, m, SPEND * len(tasks)):
                return rounds, "block", "upper_tail"
            keep.append(g)
        active = keep
    require(not active, "unresolved ARC retention suffix")
    return rounds, "ship", "all_clear"


@lru_cache(maxsize=8192)
def _vote(a, b, k, groups):
    """Test a 5% loss limit using the retention prior, counting repeated tickets."""
    missing = k - a[2] - b[2]
    if missing <= 0:
        return "count"
    if missing > a[0] - a[1] + b[0] - b[1]:
        return "all_clear"
    best = _boundary(a, b, missing)
    if best is None:
        return "more"
    vote, i, j = best
    n = a[0] + b[0]
    if vote == "ship":
        totals = (0, 0, k // 8, k // 3, 3 * k // 5, 4 * k // 5)
    else:
        totals = [min(n, (r * k + 5) // 10) for r in (12, 16, 24, 40, 80, 140)]
    weight = tickets = 0
    for t in totals:
        # Preserve the original binary64 rounding when assigning prior mass.
        goals = (round(t * a[0] / n), round(0.65 * t), round(0.94 * t)) if a[0] else (0,)
        for goal in goals:
            left = min(a[0], t, max(goal, t - b[0]))
            tickets += 1
            weight += ways(a, left) * ways(b, t - left)
    den = 40 if vote == "ship" else 40 * groups
    if weight < den * tickets * ways(a, i) * ways(b, j):
        return "more"
    return "all_clear" if vote == "ship" else "profile"


def _race(tasks, limits, current, ranked, seed):
    pairs = []
    for g, ids in enumerate(tasks):
        cut = len(ids) // 5 if ranked else 0
        pairs.append((
            Stratum(shuffle(pcg_words(seed, g, 0), ids[:cut])),
            Stratum(shuffle(pcg_words(seed, g, 1), ids[cut:])),
        ))
    active = list(range(len(tasks)))
    rounds = 0
    while active:
        risk = {
            g: sum(len(c.order) * c.errors / (c.asked + 4) for c in pairs[g]) / limits[g]
            for g in active
        }
        lead = max(active, key=risk.get)
        asked = [lead] if risk[lead] >= 1.25 else active.copy()
        rounds += 1
        for g in asked:
            require(max(pairs[g], key=allocation).take(64, current), "exhausted ARC task")
        for g in asked:
            a, b = pairs[g]
            reason = _vote(a.state(), b.state(), limits[g], len(tasks))
            if reason == "all_clear":
                active.remove(g)
            elif reason != "more":
                return rounds, "block", reason
    return rounds, "ship", "all_clear"


def draw(sizes, reference, candidate, choices, rule, method, seed):
    """Recompute the vote, stopping reason and both purchase counts."""
    require(rule in POLICIES and method in POLICIES[rule], "unknown ARC policy")
    prior = reference["hits"]
    current = _Answers(candidate["hits"])
    tasks = [range(a, b) for a, b in pairwise(accumulate(sizes, initial=0))]
    if rule == "net":
        calls, rounds, vote, reason, _ = _net(tasks, prior, current, method, seed)
        require(calls == len(current.ids), "inconsistent ARC replay count")
    else:
        tasks = [[q for q in ids if prior[q]] for ids in tasks]
        require(all(tasks), "empty ARC retention task")
        if method in ("focused", "ranked"):
            for ids in tasks:
                ids.sort(key=reference["risk"].__getitem__, reverse=True)
        limits = [len(ids) // 20 + 1 for ids in tasks]
        if method in ("fixed", "focused"):
            rounds, vote, reason = _looks(tasks, limits, current, method == "focused", seed)
        else:
            rounds, vote, reason = _race(tasks, limits, current, method == "ranked", seed)
    require(len(current.ids) == len(set(current.ids)), "duplicate ARC question")
    return dict(
        decision=vote, reason=reason, rounds=rounds, questions=len(current.ids),
        choice_calls=sum(choices[q] for q in current.ids),
    )
