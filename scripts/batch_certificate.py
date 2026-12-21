"""Certify the order from the disclosed prefixes without replaying the priority rule.

No optimizer or NumPy is needed. The certificate reader reconstructs each
paid prefix and tests if it forces a lexicographically first optimal order
and exact price. Full-data comparisons and log identity checks come later.
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.insertion_floor import bound  # noqa: E402
from scripts.learn_certificate import _Lower, _rows  # noqa: E402
from scripts.order_prices import costs  # noqa: E402
from verify_censored import history, recover  # noqa: E402
from verify_peaks import ORDER, SIZES, plain, read, require, v  # noqa: E402


def bounds(n, batch, q, depth, hits):
    """Exact cheapest total pass and failure for any completion of this prefix."""
    if not (0 < q <= n and 0 < depth <= n and 0 <= hits <= depth):
        raise ValueError("invalid observed prefix")
    if hits >= q:
        return depth, None
    if n - depth + hits < q:
        return None, depth

    def rounded(more):
        return min(n, depth + batch * ((more + batch - 1) // batch))

    return rounded(q - hits), rounded(n - q + 1 - (depth - hits))


def certificate(log, receipt, ask):
    """ask(run index, model name, first ID, count) sees only purchased cells."""
    sizes = tuple(log["sizes"])
    batch = log["batch"]
    require(
        1 <= len(sizes) <= 8
        and all(type(n) is int and n > 0 for n in sizes)
        and type(batch) is int
        and 1 <= batch <= 64,
        "invalid batch or sizes",
    )
    require(
        type(receipt) is dict
        and set(receipt)
        == {"logger", "panel", "order", "total", "extra", "calls_sha256", "requests"}
        and type(receipt["requests"]) is list,
        "unexpected certificate fields",
    )
    offsets = tuple(accumulate(sizes, initial=0))
    inf = offsets[-1] + 1
    fixed, seen, rows = _rows(log, sizes, batch, inf)
    by_model = {(r, name): (q, cells) for r, name, q, cells in rows}
    require(len(by_model) == len(rows), "duplicated challenger")
    counters = {}
    resolved = set()
    extra = 0
    digest = sha256()
    for entry in receipt["requests"]:
        require(
            type(entry) is list
            and len(entry) == 3
            and all(type(i) is int and i >= 0 for i in entry),
            "request must be a triple of indices",
        )
        r, i, t = entry
        require(r < len(log["runs"]) and t < len(sizes), "run or task out of range")
        run = log["runs"][r]
        require(i < len(run["offers"]), "offer out of range")
        name = run["models"][i + 1]
        require((r, name) in by_model, "attempted to buy an approval")
        hurdles, cells = by_model[r, name]
        require(inf not in cells[t], "already resolved task")
        key = (r, name, t)
        d, h = counters.get(key, (0, 0))
        start, width = offsets[t] + d, min(batch, sizes[t] - d)
        bits = ask(r, name, start, width)
        require(
            width > 0 and type(bits) is bytes and len(bits) == width and max(bits) <= 1,
            "invalid prefix response",
        )
        line = [r, name, start, width, "".join(map(str, bits))]
        digest.update((plain(line) + "\n").encode("utf8"))
        extra += width
        d, h = d + width, h + bits.count(1)
        counters[key] = (d, h)
        passed, failed = bounds(sizes[t], batch, hurdles[t], d, h)
        if passed is None or failed is None:
            resolved.add(key)
        cells[t] = (passed if passed is not None else inf, failed if failed is not None else inf)

    require(
        type(receipt["extra"]) is int
        and receipt["extra"] == extra
        and digest.hexdigest() == receipt["calls_sha256"],
        "purchase transcript mismatch",
    )
    table = _Lower(sizes, fixed)
    order, low = table.update(Counter(tuple(cells) for *_, cells in rows))
    require(
        plain(order) == plain(receipt["order"])
        and type(receipt["total"]) is int
        and low == receipt["total"],
        "unproved optimum or tie break",
    )
    # No unresolved task may be reached on the certified winner. Thus
    # its price is invariant across all completions, not just the minimum.
    paid = fixed
    for _, _, _, cells in rows:
        for t in order:
            passed, failed = cells[t]
            require(inf in cells[t], "winner still depends on an unknown bit")
            if passed == inf:
                paid += failed
                break
            paid += passed
        else:
            raise ValueError("no failure on a rejected offer")
    require(low == paid, "unattained lower bound")
    return dict(
        order=list(order),
        total=paid,
        seen=seen,
        extra=extra,
        calls=len(receipt["requests"]),
        cells=len(counters),
        resolved=len(resolved),
        partial=len(counters) - len(resolved),
        partial_paid=sum(v[0] for k, v in counters.items() if k not in resolved),
        calls_sha256=digest.hexdigest(),
    )


def verify(root=v.ROOT, *, folder=None):
    root = Path(root)
    folder = Path(folder) if folder else root / "batches"
    report = {"large": {}, "small": {}}
    for panel in ("fit", "test"):
        sources = history(root, panel)
        logs = {}
        for logger, order in (("large", ORDER[::-1]), ("small", ORDER)):
            name = f"{logger}-{panel}.json.gz"
            log = logs[logger] = read(root / "censored" / name)
            submitted = read(folder / name)
            expected = dict(order=order, panel=panel, sizes=SIZES, batch=64)
            require(
                set(log) == {*expected, "runs"}
                and plain({k: log[k] for k in expected}) == plain(expected)
                and (submitted["logger"], submitted["panel"]) == (logger, panel),
                "changed batch configuration",
            )
            archives = []
            for run, (identity, _, _, steps, bits, _) in zip(log["runs"], sources, strict=True):
                names = list(map(str, steps))
                require(
                    run["name"] == identity
                    and run["models"] == names
                    and len(set(names)) == len(names),
                    "changed model identity",
                )
                archives.append(dict(zip(names, bits, strict=True)))

            def ask(index, model, start, count):
                return archives[index][model][start : start + count]

            result = certificate(log, submitted, ask)
            result["controls"] = {}
            for mode in ("width-vote", "chronological-vote", "chronological-batch"):
                alternate = read(folder / mode / name)
                require(
                    alternate.pop("policy") == mode.split("-")
                    and (alternate["logger"], alternate["panel"]) == (logger, panel),
                    "different ablation",
                )
                control = certificate(log, alternate, ask)
                if mode.endswith("-vote"):
                    require(control["partial"] == 0, "whole-task control left partial votes")
                result["controls"][mode] = control
            report[logger][panel] = result

        # Full data are only needed to validate the source logs and compare
        # the certified optimum to unrestricted historical pricing.
        full = costs(SIZES, (row[4] for row in sources))
        price, winner = min((bill, seq) for seq, bill in full.prices())
        for logger, log in logs.items():
            for item, row in zip(log["runs"], sources, strict=True):
                require(
                    plain(recover(row[4], log["order"])) == plain(item["offers"]), "altered log"
                )
            r = report[logger][panel]
            require(
                (r["total"], tuple(r["order"])) == (price, winner)
                and r["seen"] == full.price(log["order"]),
                "complete table disagrees",
            )
            lower = bound(log, [row[4] for row in sources])
            require(
                r["extra"] >= lower["floor"]
                and r["total"] == lower["total"]
                and r["order"] == lower["order"],
                "incompatible lower certificate",
            )
            r["floor"] = lower["floor"]
            r["above_floor"] = r["extra"] - lower["floor"]
            require(
                all(
                    s["extra"] >= lower["floor"]
                    and all(s[k] == r[k] for k in ("total", "order", "seen"))
                    for s in r["controls"].values()
                ),
                "controls disagree about optimum or floor",
            )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=v.ROOT)
    p.add_argument("--folder", type=Path)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    result = verify(args.root, folder=args.folder)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for name, groups in result.items():
            for panel, stats in groups.items():
                print(
                    f"{name:5} {panel:4}  optimum {stats['total']:,}  "
                    f"{stats['extra']:,} extra answers in {stats['calls']:,} calls, "
                    f"{stats['resolved']:,} decisive and {stats['partial']:,} partial cells"
                )
