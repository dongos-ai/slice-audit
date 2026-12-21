"""Independent batch replay of the four policies in docs/PEAKS.md.

One byte is one correctness bit. Task offsets always follow the original
layout, even when the controller visits tasks in a different order.
Only purchased prefixes affect a decision. Shape and binary alphabet checks
cover the input archive before starting the simulation.
"""

from heapq import heappop, heappush
from itertools import accumulate


def replay(sizes, hits, policy, task_order, batch=64, *, visits=None):
    """Return one independent receipt per offer, including all paid prefix depths."""
    sizes, task_order = tuple(sizes), tuple(task_order)
    if not sizes or any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError("expected positive task sizes")
    if type(batch) is not int or batch <= 0:
        raise ValueError("expected a positive batch size")
    if policy not in ("complete", "eager", "commit", "lazy"):
        raise ValueError("unknown policy")
    tasks = len(sizes)
    if any(type(t) is not int for t in task_order) or sorted(task_order) != list(range(tasks)):
        raise ValueError("expected a permutation of task indices")
    offsets = list(accumulate(sizes, initial=0))
    if not hits or any(
        not isinstance(row, bytes)
        or len(row) != offsets[-1]
        or row.count(0) + row.count(1) != len(row)
        for row in hits
    ):
        raise ValueError("expected one binary byte string per model")

    drops = [3 * n // 100 for n in sizes]
    depths = [[0] * tasks]
    correct = [[0] * tasks]
    peak = [0] * tasks  # maximum observed successes among accepted models
    # Greatest upper count = fewest observed errors. Earlier models win ties.
    errors = [[(0, 0)] for _ in sizes]
    previous = None
    paid = switches = 0

    def buy(model, task, need_hits=None, need_errors=None):
        """Stop on reaching either absolute count, paying the entire last batch."""
        nonlocal previous, paid, switches
        n, start = sizes[task], offsets[task]
        good = n + 1 if need_hits is None else need_hits
        bad = n + 1 if need_errors is None else need_errors
        first = depth = depths[model][task]
        score = correct[model][task]
        data = hits[model]
        while depth < n:
            # Each item advances just one count by one. No earlier batch
            # than this can reach either target, even for an all-hit run.
            gap = min(good - score, bad - (depth - score))
            if gap <= 0:
                break
            if gap == 1 and batch == 1:
                score += data[start + depth]
                depth += 1
            else:
                end = min(n, depth + ((gap - 1) // batch + 1) * batch)
                score += data.count(1, start + depth, start + end)
                depth = end
        if depth > first:
            paid += depth - first
            if previous is not None and previous != model:
                switches += 1
            if visits is not None and previous != model:
                visits.append(model)
            previous = model
            depths[model][task] = depth
            correct[model][task] = score
        return score

    def lazy_pass(i, t):
        n, drop, heap = sizes[t], drops[t], errors[t]
        while True:
            # [a,b] already includes the tolerance. [lo,hi] bounds the peak.
            a = correct[i][t] + drop
            b = a + n - depths[i][t]
            lo, hi = peak[t], n - heap[0][0]
            if a >= hi:
                return True
            if b < lo:
                return False
            if a < lo and b >= hi:
                # A challenger remains the next read until a >= lo or b < hi.
                buy(i, t, lo - drop, n + drop - hi + 1)
                continue

            # Here hi > lo, so the leading reference must be unfinished.
            # With the challenger fixed, lo can only rise and hi only fall.
            # Reconsider at the first crossing of a or b on either side.
            _, ref = heappop(heap)
            good = (a if lo <= a else b) + 1
            bad = n - (b if hi > b else a)
            if heap:
                other_errors, other = heap[0]
                # An earlier competitor takes the lead at equality.
                bad = min(bad, other_errors + int(ref < other))
            score = buy(ref, t, good, bad)
            peak[t] = max(lo, score)
            heappush(heap, (depths[ref][t] - score, ref))

    if policy != "lazy":
        for t in task_order:
            peak[t] = buy(0, t)

    receipts = []
    for i in range(1, len(hits)):
        depths.append([0] * tasks)
        correct.append([0] * tasks)
        failed = None
        for t in task_order:
            if policy == "lazy":
                passed = lazy_pass(i, t)
            else:
                target = peak[t] - drops[t]
                good = target if policy == "commit" else None
                bad = None if policy == "complete" else sizes[t] - target + 1
                passed = buy(i, t, good, bad) >= target
            if not passed and failed is None:
                failed = t
                if policy != "complete":
                    break
        if failed is None:
            for t in task_order:
                if policy == "commit":
                    buy(i, t)
                score = correct[i][t]
                peak[t] = max(peak[t], score)
                if policy == "lazy":
                    heappush(errors[t], (depths[i][t] - score, i))
        receipts.append(
            dict(
                decision="ship" if failed is None else "block",
                failed_task=failed,
                paid=paid,
                depths=[row.copy() for row in depths],
                switches=switches,
            )
        )
        # Keep the previously loaded model across offer boundaries.
        paid = switches = 0
    return receipts
