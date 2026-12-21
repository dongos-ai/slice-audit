"""Reconstruct the five DataDecide policies without importing the research library.

Input masks are frozen correctness bits. A task draws from two independent
permutations (or one before a routed pilot). Eligibility, evidence and
calendar checks are split so the offline verifier can opt in per panel.
"""

from functools import lru_cache
from itertools import accumulate, pairwise, tee
from math import comb, inf

from scripts.fixed_replay import fixed
from scripts.profile_oracle import _grid, _boundary
from scripts.scale_schedule import GRID, Stratum


def shuffle(stream, ids):
    """Low 32-bit words in pairs, each reduced by masking and rejection."""
    order = list(ids)
    for i in range(len(order) - 1, 0, -1):
        mask = (1 << i.bit_length()) - 1
        j = next(stream) & mask
        while j > i:
            j = next(stream) & mask
        order[i], order[j] = order[j], order[i]
    return order


@lru_cache(maxsize=65536)
def ways(cell, total):
    """Normalize the ordered count by x! (m-x)!, common to both hypotheses."""
    n, m, x = cell
    return comb(total, x) * comb(n - total, m - x)


@lru_cache(maxsize=65536)
def verdict(a, b, pivot, limit, prior, groups):
    # Independent oracle splits the required unseen errors via marginal gains.
    # Fixed and archive-profile tests each spend 1/40 per candidate.
    need = limit - a[2] - b[2]
    if need <= 0:
        return "block"
    if need > a[0] - a[1] + b[0] - b[1]:
        return "ship"
    boundary = _boundary(a, b, need)
    if boundary is None:
        return "more"
    vote, i, j = boundary
    grid = _grid(a[0], b[0], pivot, limit, prior, vote)
    den = 40 * (groups if vote == "block" else 1)
    threshold = None
    total = 0
    for (f, g), mass in grid:
        if a[2] <= f <= a[0] - a[1] + a[2] and b[2] <= g <= b[0] - b[1] + b[2]:
            if threshold is None:
                threshold = den * sum(weight for _, weight in grid) * ways(a, i) * ways(b, j)
            total += mass * ways(a, f) * ways(b, g)
            if total >= threshold:
                return vote
    return "more"


def allocation(cell):
    """Historical binary64 priority. Untried nonempty cells go first."""
    n, m, x = cell.state()
    if n == m:
        return 0.0
    if not m:
        return inf
    rate = (x + 0.5) / (m + 1)
    return n * (rate * (1 - rate)) ** 0.5 / (m + 32)


class AuditTask:
    """Initialize from one of three compatible sets of permutations."""

    def __init__(self, order, split, method, own, other, prior):
        self.base = len(split[1])
        self.tolerance = 3 * len(order) // 100 + 1
        self.limit = self.base + self.tolerance
        if self.limit > len(order):
            raise ValueError("inactive task outside archive")
        questions, errors, fixes, seen = other
        routed = method == "routed" and 100 * (errors + fixes) <= 12 * seen
        self.prior_bp = None
        if questions and (method == "pooled" or routed):
            self.prior_bp = min(GRID, key=lambda x: abs(questions * x - 10000 * errors))
        # Repartition the *paid* pilot from its contingency counts. No
        # second look at the candidate, even when a pilot crosses cells.
        hits, lost, gained, self.initial = own
        misses = self.initial - hits
        if method in ("paired", "pooled"):
            left, right = split
        elif routed:
            left = [v for v in order if prior[v]]
            right = [v for v in order if not prior[v]]
        elif method in ("uniform", "routed"):
            self.a = Stratum([])
            self.b = Stratum(order, self.initial, lost + misses - gained)
            return
        else:
            raise ValueError("unknown trajectory policy")
        self.a = Stratum(left, hits, lost)
        self.b = Stratum(right, misses, misses - gained)

    def focus(self):
        """Preserve the original order of rounding before the 1.25 comparison."""
        p, q, r = self.a.state()
        u, v, w = self.b.state()
        if not p:
            return (u * w / (v + 4) - self.base) / self.tolerance
        if not q or (u and not v):
            return 0.0
        return (p * r / (q + 4) - u * (v - w) / (v + 4)) / self.tolerance

    def buy(self, current):
        cell = max((self.a, self.b), key=allocation)
        block = cell.take(64, current)
        if not block:
            raise ArithmeticError("undecided after census")
        return block

    def decision(self, groups):
        return verdict(self.a.state(), self.b.state(), self.base, self.limit, self.prior_bp, groups)


def pilot(ids, prior, current):
    hits = lost = gained = 0
    for q in ids:
        if prior[q]:
            hits += 1
            lost += not current[q]
        else:
            gained += current[q]
    return hits, lost, gained, len(ids)


def profile(orders, splits, prior, current, method):
    if len(orders) == 1 and method in ("pooled", "routed"):
        method = "paired"
    if method in ("uniform", "routed"):
        first = [u[:64] for u in orders]
    else:
        first = [a[:64] for a, _ in splits]
    observed = [pilot(ids, prior, current) for ids in first]
    totals = tuple(map(sum, zip(*observed, strict=True)))
    tasks = []
    for order, split, remove in zip(orders, splits, observed, strict=True):
        other = tuple(a - b for a, b in zip(totals, remove, strict=True))
        tasks.append(AuditTask(order, split, method, remove, other, prior))
    active = list(range(len(tasks)))
    count = sum(t.initial for t in tasks)
    rounds = 1
    asked = active.copy()
    while active:
        for g in asked:
            task = tasks[g]
            vote = task.decision(len(tasks))
            if vote == "block":
                reason = "count" if task.a.errors + task.b.errors >= task.limit else "profile"
                return count, rounds, "block", reason, g
            if vote == "ship":
                active.remove(g)
        if not active:
            return count, rounds, "ship", "all_clear", -1
        scores = {i: tasks[i].focus() for i in active}
        leading = max(active, key=scores.get)
        asked = [leading] if scores[leading] >= 1.25 else active.copy()
        rounds += 1
        for i in asked:
            count += len(tasks[i].buy(current))
    raise RuntimeError("incomplete audit")


def trials(sizes, prior, current, seed, stream):
    """Recreate the declared task and cell streams, including cross-policy reuse."""
    uniform, paired, looks = [], [], []
    for task, (a, b) in enumerate(pairwise(accumulate(sizes, initial=0))):
        ids = range(a, b)
        # The archive's one-word seeds leave two zero padding words. A
        # trailing zero cell therefore selects exactly the fixed-look stream.
        # Reuse raw words only. Each shuffle still has its own modulus, rejection
        # sequence and cursor. Larger seed inputs keep the general implementation.
        look = stream(seed, task)
        if 0 <= seed < 1 << 32:
            look, hit = tee(look)
        else:
            hit = stream(seed, task, 0)
        whole, miss = tee(stream(seed, task, 1))
        looks.append(shuffle(look, ids))
        uniform.append(shuffle(whole, ids))
        paired.append(
            (
                shuffle(hit, (i for i in ids if prior[i])),
                shuffle(miss, (i for i in ids if not prior[i])),
            )
        )
    result = {"fixed": fixed(looks, prior, current)}
    for name in ("uniform", "paired", "pooled", "routed"):
        result[name] = profile(uniform, paired, prior, current, name)
    return result


def expand(row, sizes):
    """Unpack task integers into the original contiguous 0/1 vector."""
    return b"".join(x.to_bytes(n, "little") for x, n in zip(row, sizes, strict=True))
