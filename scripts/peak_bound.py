"""Verify an offline peak-rule certificate using only integer arithmetic.

The upper witness fixes individual bits by count within each model and task.
The lower witness prices blocked offers, optionally after splitting on which
accepted scores supply witnesses. No producer, solver or data loader is used.
"""


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _ints(row, width, *, wire=False):
    return (
        (type(row) is list or (not wire and type(row) is tuple))
        and len(row) == width
        and all(type(x) is int for x in row)
    )


def _receipt(sizes, counts, drops, result):
    """Rebuild the census path, checking the extreme completions at each step."""
    fields = {"accepted", "positive", "negative", "paid", "proof"}
    _require(type(result) is dict and set(result) == fields, "receipt fields")
    pos, neg = result["positive"], result["negative"]
    for table in (pos, neg):
        _require(
            type(table) is list
            and len(table) == len(counts)
            and all(_ints(row, len(sizes), wire=True) for row in table),
            "receipt dimensions or integer type",
        )
    paid = 0
    for row, yes, no in zip(counts, pos, neg, strict=True):
        for n, c, a, b in zip(sizes, row, yes, no, strict=True):
            _require(0 <= a <= c and 0 <= b <= n - c, "unavailable bits")
            paid += a + b
    _require(type(result["paid"]) is int and result["paid"] == paid, "receipt cost")

    accepted, blocked = [0], []
    tasks = range(len(sizes))
    for i in range(1, len(counts)):
        if all(counts[i][t] + drops[t] >= counts[j][t] for j in accepted for t in tasks):
            _require(
                all(pos[i][t] + neg[j][t] >= sizes[t] - drops[t] for j in accepted for t in tasks),
                f"unproved pass at model {i}",
            )
            accepted.append(i)
        else:
            _require(
                any(pos[j][t] + neg[i][t] > sizes[t] + drops[t] for j in accepted for t in tasks),
                f"unproved block at model {i}",
            )
            blocked.append(i)
    _require(
        _ints(result["accepted"], len(accepted), wire=True) and result["accepted"] == accepted,
        "accepted path",
    )
    return accepted, blocked, paid


def _costs(sizes, counts, drops, accepted, blocked):
    """Derive opening fees and eligibility from the census alone."""
    base = 0
    cells = {}
    for t, (n, d) in enumerate(zip(sizes, drops, strict=True)):
        suffix = n - d
        base += (len(accepted) - 1) * suffix
        for j in reversed(accepted):
            score = counts[j][t]
            suffix = min(suffix, score) if j else 0
            eligible = tuple(
                k for k, i in enumerate(blocked) if j < i and counts[i][t] + d < score
            )
            cells[j, t] = (score - suffix, n + d + 1 - score, eligible)
    return base, cells


def _lower(proof, base, cells, width, paid):
    """Both children must certify their branch, even if the receipt uses only one."""
    if not width:
        _require(type(proof) is list and not proof, "expected empty price list")
    pending = [(proof, base, frozenset(), frozenset())]
    while pending:
        node, fixed, bought, skipped = pending.pop()
        if type(node) is dict:
            _require(
                set(node) == {"cell", "buy", "skip"} and _ints(node["cell"], 2, wire=True),
                "branch schema",
            )
            cell = tuple(node["cell"])
            _require(
                cell in cells and cell not in bought and cell not in skipped,
                "invalid or repeated branch cell",
            )
            pending.append((node["skip"], fixed, bought, skipped | {cell}))
            pending.append((node["buy"], fixed + cells[cell][0], bought | {cell}, skipped))
        elif node is None:
            covered = set()
            for cell, (_, _, eligible) in cells.items():
                if cell not in skipped:
                    covered.update(eligible)
            _require(len(covered) < width, "feasible branch marked impossible")
        else:
            _require(
                _ints(node, width, wire=True) and all(price >= 0 for price in node),
                "invalid block prices",
            )
            for cell, (fee, cost, eligible) in cells.items():
                if cell in skipped:
                    continue
                excess = sum(max(0, node[k] - cost) for k in eligible)
                _require(excess <= (0 if cell in bought else fee), "unfunded price excess")
            _require(fixed + sum(node) >= paid, "lower bound below receipt cost")


def check(sizes, counts, result, drops=None):
    """Return the exact optimum or raise ValueError on invalid inputs or proof.

    counts[model][task] holds census hits. sizes and optional drops are
    per-task integer sequences. The receipt and proof use JSON types.
    """
    _require(
        type(sizes) in (tuple, list) and sizes and all(type(n) is int and n > 0 for n in sizes),
        "task sizes",
    )
    if drops is None:
        drops = [3 * n // 100 for n in sizes]
    _require(
        _ints(drops, len(sizes)) and all(0 <= d <= n for d, n in zip(drops, sizes, strict=True)),
        "task tolerances",
    )
    _require(type(counts) in (tuple, list) and counts, "empty census")
    for row in counts:
        _require(
            _ints(row, len(sizes)) and all(0 <= c <= n for c, n in zip(row, sizes, strict=True)),
            "census counts",
        )
    accepted, blocked, paid = _receipt(sizes, counts, drops, result)
    base, cells = _costs(sizes, counts, drops, accepted, blocked)
    _lower(result["proof"], base, cells, len(blocked), paid)
    return paid
