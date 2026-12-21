"""Hindsight Record prices when the choice of task order can vary across histories."""

from collections import defaultdict


def _minimum(rejected, width):
    """Minimum variable cost for a group sharing a single permutation."""
    end = 1 << width
    tasks = range(width)
    charge = [[0] * width for _ in range(end)]
    for row in rejected:
        bucket = charge[row.failures]
        for t in tasks:
            bucket[t] += row.visits[t]

    # A rejection still needs work with tasks S left exactly when its failure
    # set is a subset of S. Sum those buckets for every possible next task.
    for t in tasks:
        bit = 1 << t
        for s in range(end):
            if s & bit:
                dest, src = charge[s], charge[s ^ bit]
                for j in tasks:
                    dest[j] += src[j]

    best = [0] * end
    for s in range(1, end):
        best[s] = min(charge[s][t] + best[s ^ (1 << t)] for t in tasks if s & (1 << t))
    return best[-1]


def bounds(pricer, runs):
    """Minimum pooled answers under six retrospective choices of task priority.

    Pass the same verified runs in the same order used by order_prices.costs.
    The price table has no model identifiers, so equal-length permutations of
    its input cannot be detected here. Count initialization and all promotion
    cleanup, including at the last offer. Changing order can change the first
    failure and the bill, while keeping all approvals and rejections fixed.

    The selector sees outcomes for free. On each rejection the offer-level
    selector can put the cheapest failing task first, paying its decisive
    prefix in whole batches. These optimistic prices hold proposals and
    Record's one-visit, unknown-horizon obligations fixed.
    """
    width = len(pricer.greedy)
    if not 1 <= width <= 16:
        raise ValueError("expected 1 to 16 tasks")
    groups = {level: defaultdict(list) for level in ("global", "size", "mixture", "cell", "run")}
    names = set()
    fixed = cheapest = 0
    for meta, offers in zip(runs, pricer._runs, strict=True):
        name, mix, size, steps, hits, _ = meta
        if (
            any(type(key) is not str or not key for key in (name, mix, size))
            or name in names
            or len(offers) + 1 != len(steps)
            or len(steps) != len(hits)
        ):
            raise ValueError("invalid run identity or offer count")
        names.add(name)
        fixed += sum(row.fixed for row in offers)
        rejects = [row for row in offers if row.failures]
        if not rejects:
            continue
        for row in rejects:
            cheapest += min(depth for t, depth in enumerate(row.visits) if row.failures & (1 << t))
        groups["global"][None].extend(rejects)
        groups["size"][size].extend(rejects)
        groups["mixture"][mix].extend(rejects)
        groups["cell"][mix, size].extend(rejects)
        groups["run"][name].extend(rejects)

    result = {
        level: fixed + sum(_minimum(rows, width) for rows in partition.values())
        for level, partition in groups.items()
    }
    result["offer"] = fixed + cheapest
    for level in ("size", "mixture"):
        if not (
            result["offer"] <= result["run"] <= result["cell"] <= result[level] <= result["global"]
        ):
            raise ArithmeticError("finer choice increased an optimal bill")
    return result
