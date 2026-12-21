"""Offline minimum prefix cost on one task with a fixed first-blocker trace.

Each unrevealed bit is free to take either value. For accepted rows let
L be the largest visible hit count and H the largest possible hit count
(size minus visible misses). Both peak extremes can be attained. Earlier
verdicts already hold for every completion and cannot restrict these bits.
The actual prior peak P satisfies L <= P <= H.

An unprocessed suffix can ask the earlier rows for L >= R and H <= U.
Initially (R,U) = (0,n). At depth k the current row has a hits and upper
score z = n - (k-a). A fail requires L >= z+d+1. A clear requires H <= a+d.
A promotion also needs z <= U, and supplies the lower requirement itself
when a >= R. These are necessary and sufficient by the independent tail
completions, with equality at the tolerance always passing.

Store the minimum suffix price at (L,H) as min_j f_j(L)+g_j(H), with f_j
nonincreasing and g_j nondecreasing on the feasible domain. The empty
suffix costs zero. Failing and clearing rows add a one-variable minimum
depth. On promotion minimize

    k + f_j(max(L,a)) + g_j(max(H,z))     over k with H <= a+d.

Since f_j(max(L,a)) = min(f_j(L),f_j(a)), each old f_j survives with a
new upper cost. All branches using f_j(a) merge into ONE term with f=0.
The resulting upper costs stay nondecreasing because increasing H only
raises prices and removes choices. This gives at most one new term per
promotion instead of a two-dimensional grid. Finally minimize over the
initial prefix with L=a and H=z. No threshold for an unseen offer is due.
For t models of n items the sweeps below take O(t*n*(t+log(n))) time and
O(t*n) space. Infinity marks an impossible requirement. All finite costs
use integers.

This is a certificate price given the entire trace. It does not describe
an online algorithm for discovering the optimal prefixes.
"""

from bisect import bisect_right
from math import inf


def _prefixes(bits, batch, hits=0, misses=0):
    """Legal depths in decreasing order, retaining a possible short last batch."""
    n = k = len(bits)
    a = bits.count(1)
    while a >= hits and k - a >= misses:
        yield k, a, n - k + a
        if not k:
            break
        prev = (k - 1) // batch * batch
        a -= bits.count(1, prev, k)
        k = prev


def _promotion(terms, bits, batch, peak, upper, d, score):
    """Pull the suffix price back through a row that joins the accepted set."""
    n = len(bits)
    # Even a fully revealed prior peak must pass. No possible earlier
    # upper score can exceed the tightest future pass ceiling.
    options = list(_prefixes(bits, batch, peak - d, n - upper))
    high = min(upper, score + d)
    neg_hits = [-a for _, a, _ in options]
    tops = [z for _, _, z in options]
    # For z <= H, H <= a+d, eligible depths form an initial segment of
    # options. For H <= z, H <= a+d, a depth contributes a constant cost
    # through min(z,a+d). Both descriptions agree at z=H.
    stops = [
        min(bisect_right(neg_hits, d - h), bisect_right(tops, h))
        for h in range(peak, high + 1)
    ]
    cuts = [min(z, a + d, high) for _, a, z in options]

    def prices(g, extra):
        end_cost = [inf] * (high + 1)
        running = [inf]
        for (k, a, z), cut in zip(options, cuts, strict=True):
            cost = k if extra is None else k + extra[a]
            running.append(min(running[-1], cost))
            if cut >= peak:
                end_cost[cut] = min(end_cost[cut], cost + g[z])
        best = inf
        for h in range(high, peak - 1, -1):
            best = min(best, end_cost[h])
            end_cost[h] = min(best, running[stops[h - peak]] + g[h])
        return end_cost

    result, reset = [], None
    for f, g in terms:
        # None represents the identically zero lower cost. If f(peak) is
        # infinite no prior prefix can pay it. Apply the same test to f(a)
        # using this model's true score as its greatest possible a.
        if f is not None and f[peak] < inf:
            result.append((f, prices(g, None)))
        if f is None or f[score] < inf:
            piece = prices(g, f)
            if reset is None:
                reset = piece
            else:
                for h in range(peak, high + 1):
                    reset[h] = min(reset[h], piece[h])
    if reset is not None:
        # Even at the most favorable prior L, a surviving term must
        # improve on the reset price somewhere to change the minimum.
        result = [
            (f, g) for f, g in result
            if any(f[peak] + g[h] < reset[h] for h in range(peak, high + 1))
        ]
        result.append((None, reset))
    return result, high


def _history(rows, events, n, d):
    """Validate even skipped rows. Only promotions change the true peak."""
    peak, history = 0, []
    for i, (row, event) in enumerate(zip(rows, events, strict=True)):
        if type(row) is not bytes or len(row) != n or not n or row.count(0) + row.count(1) != n:
            raise ValueError("expected equal positive lengths and binary bytes")
        score = row.count(1)
        if i == 0:
            if event != "initial":
                raise ValueError("first row must be initial")
            peak = score
        elif event != "skip":
            if event not in ("clear", "ship", "fail") or (score + d < peak) != (event == "fail"):
                raise ValueError(f"event inconsistent with census at row {i}")
            history.append((row, event, peak, score))
            if event == "ship":
                peak = max(peak, score)
    return history


def minimum(rows, events, batch):
    """Return an integer cost including the initial model.

    rows consists of one byte string of 0/1 answers per model. After
    'initial', a 'ship' passes and enters the peak. On a rejected offer
    'clear' precedes the first failure, 'fail' names it, and 'skip'
    follows it. The latter three never enter the peak.
    """
    if type(batch) is not int or batch <= 0:
        raise ValueError("expected a positive batch size")
    if (
        not isinstance(rows, (list, tuple)) or not rows or type(rows[0]) is not bytes
        or not isinstance(events, (list, tuple)) or len(rows) != len(events)
    ):
        raise ValueError("expected one event per row")
    n = len(rows[0])
    d = 3 * n // 100
    history = _history(rows, events, n, d)
    upper = n
    terms = [(None, [0] * (n + 1))]
    for bits, event, peak, score in reversed(history):
        if event == "ship":
            terms, upper = _promotion(terms, bits, batch, peak, upper, d, score)
        elif event == "clear":
            upper = min(upper, score + d)
            options = list(_prefixes(bits, batch, hits=peak - d))
            neg_hits = [-a for _, a, _ in options]
            for h in range(peak, upper + 1):
                cost = options[bisect_right(neg_hits, d - h) - 1][0]
                for _, g in terms:
                    g[h] += cost
        else:
            # No prefix can certify the failure below this lower peak.
            low = score + d + 1
            options = list(_prefixes(bits, batch, misses=n + d + 1 - peak))
            tops = [z for _, _, z in options]
            costs = [
                options[bisect_right(tops, bound - d - 1) - 1][0]
                for bound in range(low, peak + 1)
            ]
            updated = []
            for f, g in terms:
                extra = [inf] * low
                if f is None:
                    extra.extend(costs)
                else:
                    extra.extend(f[bound] + cost for bound, cost in enumerate(costs, low))
                updated.append((extra, g))
            terms = updated
    best = inf
    for k, a, z in _prefixes(rows[0], batch, misses=n - upper):
        for f, g in terms:
            best = min(best, k + g[z] + (0 if f is None else f[a]))
    if best == inf:
        raise ArithmeticError("the census should always certify its own trace")
    return best
