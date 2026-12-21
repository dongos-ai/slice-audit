"""Independent arbitrary-item certificate prices using a reverse dynamic program.

Given the already accepted models, l = maximum revealed hits and
h = maximum possible score. The cost of a suffix has the form
min_j (f_j(l) + g_j(h)), with f nonincreasing and g nondecreasing.
All scores 0..N are represented. There is no grid reduction or assumption
about which model supplies a blocker. See docs/ORDER-PROOF.md.
"""


def minimum(n, counts, events):
    if type(n) is not int or n < 1 or not counts or len(counts) != len(events):
        raise ValueError("nonempty aligned task required")
    if events[0] != "initial" or "initial" in events[1:]:
        raise ValueError("expected one initial acceptance")
    if any(type(c) is not int or not 0 <= c <= n for c in counts):
        raise ValueError("invalid task total")
    # Impossible states may accumulate extra nonnegative costs. All feasible
    # certificates cost less than this bound.
    inf = n * len(counts) + 1
    drop = 3 * n // 100
    zero = [0] * (n + 1)
    terms = [(zero, zero)]
    points = range(n + 1)
    for c, event in zip(reversed(counts), reversed(events), strict=True):
        if event == "skip":
            continue
        if event == "fail":
            extra = [n + drop + 1 - x if x > c + drop else inf for x in points]
            terms = [([cost + delta for cost, delta in zip(f, extra)], g) for f, g in terms]
            continue
        q = [max(0, x - drop) if x <= c + drop else inf for x in points]
        if event == "clear":
            terms = [(f, [cost + delta for cost, delta in zip(g, q)]) for f, g in terms]
            continue
        if event not in ("ship", "initial"):
            raise ValueError("unknown event")

        # For a promoted candidate, b paid misses set the candidate upper
        # score to n-b. If this is below h, choosing exactly h costs less
        # and leaves the same updated peak. Optimize u>=max(c,h).
        carry = []
        reset = [inf] * (n + 1)
        for f, g in terms:
            upper, hit = inf, inf
            misses = [inf] * (n + 1)
            take = [inf] * (c + 1)
            for u in range(n, c - 1, -1):
                upper = min(upper, n - u + g[u])
                misses[u] = upper
            misses[:c] = [upper] * c
            # f(max(l,a)) = min(f(l),f(a)). The first choice needs
            # a=q(h) hits. In the second, a can range from q(h) to c.
            for a in range(c, -1, -1):
                hit = min(hit, a + f[a])
                take[a] = hit
            carry.append((f, [m + t for m, t in zip(misses, q)]))
            for h in range(min(n, c + drop) + 1):
                value = misses[h] + take[q[h]]
                if value < reset[h]:
                    reset[h] = value
        # The reset cost is independent of l. When f is zero everywhere
        # both branches can be merged into the reset term.
        terms = [(f, g) for f, g in carry if f is not zero] + [(zero, reset)]
    result = min(f[0] + g[0] for f, g in terms)
    if result >= inf:
        raise ValueError("events disagree with the full response table")
    return result
