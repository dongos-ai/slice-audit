"""Independent two-task reconstruction of the fixed replacement screen.

No NumPy or inference imports. Start with the per-task permutations from the
offline verifier, consume the mandatory pilots, then use the opposite pilot
to choose a partition. The profile oracle evaluates the integer boundaries.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import chain

from scripts.profile_oracle import action


# Fractions of mistakes among the reference's correct pilot responses.
GRID = (0, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6500, 8000, 10000)
BATCH = 64


def hint(other, prior, current):
    n = sum(prior[q] for q in other)
    lost = sum(prior[q] and not current[q] for q in other)
    return min(GRID, key=lambda bp: abs(n*bp - 10000*lost)) if n else None


@dataclass
class Stratum:
    order: list
    asked: int = 0
    errors: int = 0

    def take(self, size, current):
        ids = self.order[self.asked:self.asked+size]
        self.asked += len(ids)
        self.errors += sum(not current[q] for q in ids)
        return ids

    def state(self):
        return len(self.order), self.asked, self.errors

    def priority(self):
        # Square the allocation rule and compare rational numbers. Probe a
        # nonempty untried stratum first. Exact ties go to the first one.
        n, m, x = self.state()
        if m == n:
            return (0, 0)
        if not m:
            return (2, 0)
        return (1, Fraction(n*n*(2*x+1)*(2*m-2*x+1), (m+1)**2 * (m+BATCH//2)**2))


class Task:
    def __init__(self, ids, other, method, prior, current):
        self.base = sum(not prior[i] for i in ids)
        self.tolerance = 3 * len(ids) // 100 + 1
        self.limit = self.base + self.tolerance
        if self.limit > len(ids):
            raise ValueError("the archived screen requires two nonvacuous tasks")
        self.prior_bp = None
        changes = sum(prior[q] != current[q] for q in other)
        route = method == "routed" and changes <= 7
        if route:
            self.prior_bp = hint(other, prior, current)
        self.a = Stratum([i for i in ids if route and prior[i]])
        self.b = Stratum([i for i in ids if not (route and prior[i])])
        left = sum(prior[i] for i in ids[:BATCH]) if route else 0
        self.a.take(left,current)
        self.b.take(BATCH-left,current)

    def focus(self):
        # Compare the signed projection of lost reference hits minus gains
        # on the old misses, in units of the tolerated change.
        p, q, r = self.a.state()
        u, v, w = self.b.state()
        if not p:
            return (Fraction(u*w,v+4) - self.base) / self.tolerance
        if not q or (u and not v):
            return Fraction(0)
        return (Fraction(p*r,q+4) - Fraction(u*(v-w),v+4)) / self.tolerance

    def vote(self):
        return action(self.a.state(),self.b.state(),self.base,self.limit,self.prior_bp)

    def buy(self, current):
        cell = max((self.a,self.b),key=Stratum.priority)
        block = cell.take(BATCH,current)
        if not block:
            raise ArithmeticError("undecided after census")
        return block


def replay(orders, prior, current, method):
    """Both tasks spend 64 first. Never drop the rest of a paid final batch."""
    if len(orders)!=2 or any(len(x)<BATCH for x in orders) or method not in ("uniform","routed"):
        raise ValueError("requires both ARC tasks and a sequential policy")
    pilots = [order[:BATCH] for order in orders]
    batches = [pilots[0]+pilots[1]]
    tasks = [Task(order,pilots[1-i],method,prior,current) for i,order in enumerate(orders)]
    active = [0,1]
    asked = active.copy()
    while True:
        for i in asked:
            task = tasks[i]
            decision = task.vote()
            if decision == "block":
                reason = "count" if task.a.errors+task.b.errors >= task.limit else "profile"
                return "block",reason,batches
            if decision == "ship":
                active.remove(i)
            elif decision != "more":
                raise ArithmeticError("invalid profile response")
        if not active:
            return "ship","all_clear",batches
        lead = max(active,key=lambda i: tasks[i].focus())
        asked = [lead] if tasks[lead].focus() >= Fraction(5,4) else active.copy()
        batches.append([q for i in asked for q in tasks[i].buy(current)])


def compare(row, timed, replayed, choices):
    decision, reason, batches = replayed
    key = row["size"],row["rep"],row["method"]
    ids = list(chain.from_iterable(batches))
    if (row["decision"],row["questions"],row["choices"],row["rounds"]) != (
        decision,len(ids),sum(choices[q] for q in ids),len(batches)
    ):
        raise ValueError(f"{key} independently replayed screen disagrees")
    if timed is not None and (timed["batches"] != batches or timed["reason"] != reason):
        raise ValueError(f"{key} independently replayed trial disagrees")
