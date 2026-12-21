"""Fixed panel definitions and compatible policy interfaces for net losses."""

from dataclasses import dataclass
import numpy as np
from .bounds import BLOCK, SHIP
from .gate import audit, Record
from .race import race

POLICIES = ("fixed", "uniform", "paired", "pooled", "routed")


@dataclass
class Net:
    groups: list
    reference: np.ndarray
    targets: list
    pct: int

    def vote(self, wrong):
        if np.ma.is_masked(wrong):
            raise ValueError("incomplete candidate errors")
        wrong = np.asarray(wrong)
        if wrong.dtype.kind != "b" or wrong.shape != self.reference.shape:
            raise ValueError("expected one Boolean candidate error per item")
        return (
            BLOCK if any(wrong[g].sum() >= b for g, b in zip(self.groups, self.targets)) else SHIP
        )

    def args(self, policy, batch=64):
        if policy not in POLICIES[1:]:
            raise ValueError("unknown profile policy")
        return dict(
            targets=self.targets,
            baseline=self.reference,
            batch=batch,
            rank=policy != "uniform",
            pool=policy in ("pooled", "routed") and len(self.groups) > 1,
            route=0.12 if policy == "routed" and len(self.groups) > 1 else None,
        )

    def run(self, policy, ask, seed, batch=64, detail=False):
        if not self.groups:
            return Record(SHIP, 0, 0, "vacuous", -1)
        risk = np.zeros(len(self.reference))
        if policy == "fixed":
            return audit(
                self.groups, risk, ask, seed, prefix=0, extra=0, targets=self.targets, detail=detail
            )
        return race(self.groups, risk, ask, seed, detail=detail, **self.args(policy, batch))


def target_sets(sizes, reference, pct=3):
    if np.ma.is_masked(reference) or np.ma.is_masked(sizes):
        raise ValueError("incomplete reference or group sizes")
    reference = np.asarray(reference)
    sizes = np.asarray(sizes)
    if (
        reference.dtype.kind != "b"
        or reference.ndim != 1
        or sizes.ndim != 1
        or not sizes.size
        or sizes.dtype.kind not in "iu"
        or sum(map(int, sizes)) != len(reference)
        or sizes.min() < 1
        or type(pct) is not int
        or not 0 <= pct < 100
    ):
        raise ValueError("invalid net-accuracy design")
    # Copy to an immutable buffer so the strata cannot diverge from the frozen counts.
    reference = np.frombuffer(reference.tobytes(), dtype=bool)
    groups = []
    targets = []
    pos = 0
    for n in map(int, sizes):
        item = np.arange(pos, pos + n)
        pos += n
        limit = n - int(reference[item].sum()) + pct * n // 100 + 1
        if limit <= n:
            groups.append(item)
            targets.append(limit)
    return Net(groups, reference, targets, pct)


def edges(steps, mode):
    if any(b <= a for a, b in zip(steps, steps[1:])):
        raise ValueError("require strictly increasing steps")
    for i in range(1, len(steps)):
        if mode == "next":
            yield i - 1, i
        elif mode == "anchor":
            if i % 5:
                yield i - i % 5, i
        else:
            raise ValueError("unknown checkpoint cadence")
