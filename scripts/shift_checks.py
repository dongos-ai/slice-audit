"""Attribute paired Record bills and check them against a single partial log.

The envelopes see only Large's receipts. Prices and reports from the other
four orders enter after the bounds calculation. Per-offer checks here are
necessary conditions. Verification of the underlying bits belongs upstream.
"""

from scripts.censored_bound import verify_prices


METHODS = ("large", "small", "robust", "preserve", "trained")


def _pair(left, right, n):
    prefix = []
    for a, b in zip(left, right, strict=True):
        if a != b:
            break
        prefix.append(a)
    return dict(
        prefix=prefix,
        inside=0,
        beyond=0,
        changed=0,
        saved=0,
        by_task=[dict(rejections=0, saved=0, changed=0) for _ in range(n)],
    )


def _attribute(pair, before, after):
    paid, task = before
    new, blocker = after
    inside = task in pair["prefix"]
    if (inside or blocker in pair["prefix"]) and (paid, task) != (new, blocker):
        raise ValueError("shared prefix failure must have identical price and blocker")
    pair["inside" if inside else "beyond"] += 1
    bucket = pair["by_task"][task]
    bucket["rejections"] += 1
    for stats in (bucket, pair):
        stats["saved"] += paid - new
        stats["changed"] += task != blocker


def _rejection(sizes, orders, offers, row, initial):
    """Check each claimed stop using the known path and its own reported blocker."""
    _, q, depths, failed = row
    stops = {f for _, f in offers.values()}
    known = set(orders["large"][: orders["large"].index(failed) + 1])
    if any(not q[t] for t in stops):
        raise ValueError("zero hurdle cannot fail")
    for method, (paid, blocker) in offers.items():
        low = high = initial
        for t in orders[method]:
            if t in known:
                low += depths[t]
                high += depths[t]
            elif q[t]:
                need = sizes[t] - q[t] + 1 if t == blocker else q[t]
                low += min(sizes[t], 64 * ((need + 63) // 64))
                high += sizes[t]
            if t in stops:
                if blocker != t:
                    raise ValueError("order skips an earlier known failure")
                break
        if not low <= paid <= high:
            raise ValueError("impossible charge through the reported blocker")


def analyze(orders, details, logged, sizes):
    """Pair runs and offers in input order. Savings are reference minus selected.

    Each prices entry holds the lower bill, upper bill and possible changes
    from Large. Delta vectors count first blockers by task minus Large's counts.
    """
    sizes, logged = tuple(sizes), list(logged)
    n = len(sizes)
    if set(orders) != set(METHODS) or set(details) != set(METHODS):
        raise ValueError("expected all five policies")
    prices = verify_prices(sizes, orders["large"], logged, orders)["prices"]
    contrasts = {
        (a, b): _pair(orders[a], orders[b], n)
        for a, b in (("large", "robust"), ("robust", "trained"))
    }
    paid = dict.fromkeys(METHODS, 0)
    changed = dict.fromkeys(METHODS, 0)
    delta = {m: [0] * n for m in METHODS}
    runs = count = rejected = 0
    for group in zip(*(details[m] for m in METHODS), strict=True):
        if not group[0]:
            raise ValueError("missing offers within a run")
        runs += 1
        previous = None
        for i, items in enumerate(zip(*group, strict=True)):
            if count == len(logged):
                raise ValueError("missing Large receipt")
            row = logged[count]
            count += 1
            cost, q, depths, failed = row
            initial = cost - sum(depths)
            if (initial > 0) != (i == 0) or initial > sum(sizes):
                raise ValueError("initial work must occur exactly once per run")
            if previous is not None and (
                any(a > b for a, b in zip(previous, q, strict=True))
                or (failed is not None and previous != tuple(q))
            ):
                raise ValueError("inconsistent post-offer thresholds")
            previous = tuple(q)
            offers = dict(zip(METHODS, items, strict=True))
            for method, (bill, stop) in offers.items():
                if (
                    type(bill) is not int
                    or bill <= 0
                    or (stop is not None and (type(stop) is not int or not 0 <= stop < n))
                ):
                    raise ValueError("invalid price or task")
                if (stop is None) != (failed is None):
                    raise ValueError("orders changed a verdict")
                if (method == "large" or failed is None) and (bill, stop) != (cost, failed):
                    raise ValueError("Large receipt or promotion mismatch")
                paid[method] += bill
                if stop != failed:
                    changed[method] += 1
                    delta[method][failed] -= 1
                    delta[method][stop] += 1
            if failed is not None:
                rejected += 1
                _rejection(sizes, orders, offers, row, initial)
                for (a, b), pair in contrasts.items():
                    _attribute(pair, offers[a], offers[b])
    if not runs or count != len(logged):
        raise ValueError("empty panel or extra Large receipts")
    for method, (lo, hi, possible) in prices.items():
        if not lo <= paid[method] <= hi or changed[method] > possible:
            raise ValueError("result outside the Large log envelope")
    return dict(
        runs=runs,
        offers=count,
        promotions=count - rejected,
        rejections=rejected,
        paid=paid,
        changed=changed,
        delta=delta,
        prices=prices,
        **{f"{a}_to_{b}": pair for (a, b), pair in contrasts.items()},
    )
