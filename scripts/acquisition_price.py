"""Price the extra answers needed to identify every fixed-order Record bill.

The only permitted new observations are whole batches extending each
model-task prefix. A skipped task t with positive hurdle on a rejection
must eventually have a decisive prefix. While undecided, complete it to
pass on the last hit or fail on the last miss, both on the final question.
Price the order beginning with t followed by the logged blocker. Both
versions pay the full size of t, but only one pays the blocker. Keeping
all other cells fixed makes even the pooled bill ambiguous.

Conversely, one decisive prefix per such cell gives all order prices.
The result assumes fixed challengers, independent freedom to fill unseen
answers and disjoint (run, checkpoint, item) addresses. Identical bit
patterns alone do not identify two models as the same model. This is a
retrospective cost of identifying all bills, not just an optimal order.
"""

import argparse
from itertools import accumulate, pairwise
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verify_censored import history  # noqa: E402
from verify_peaks import ORDER, SIZES, plain, read, require, v  # noqa: E402
from verify_record import _plan  # noqa: E402


def _visit(row, start, end, threshold, batch):
    """Acquire only the next batch until all remaining completions agree."""
    hits = 0
    for left in range(start, end, batch):
        right = min(end, left + batch)
        hits += row.count(1, left, right)
        if hits >= threshold:
            return right - start, False
        if hits + end - right < threshold:
            return right - start, True
    raise ValueError("inconclusive complete task")


def _keys(sources):
    names, keys = set(), set()
    for name, steps, hits in sources:
        require(name not in names and len(steps) == len(hits) >= 2, "duplicate or incomplete run")
        names.add(name)
        require(
            all(type(i) is int and i > 0 for i in steps) and all(a < b for a, b in pairwise(steps)),
            "repeated or unordered checkpoint",
        )
        keys.update((name, step) for step in steps)
    return keys


def price(sizes, order, sources, logs, batch=64):
    """Compare a prefix retrieval against the complete-data decisive positions.

    Sources contain (run name, steps, list of flat bytes) in log order.
    Cheapest, actual and worst are additional costs above the original bill.
    Minimum, retrieved and maximum include that bill and all initialization.
    """
    sources = tuple(sources)
    models = len(_keys(sources))
    require(
        models
        and sizes
        and all(type(n) is int and n > 0 for n in sizes)
        and type(batch) is int
        and 1 <= batch <= 64
        and all(type(t) is int for t in order)
        and sorted(order) == list(range(len(sizes))),
        "invalid suite or batch",
    )
    spans = tuple(pairwise(accumulate(sizes, initial=0)))
    vectors = {row for _, _, hits in sources for row in hits}
    seen = cheapest = actual = worst = full = 0
    rejections = skipped = free = hidden_fails = 0

    def rounded(t, count):
        return min(sizes[t], (count + batch - 1) // batch * batch)

    for (name, steps, hits), log in zip(sources, logs, strict=True):
        require(
            type(log) is dict
            and set(log) == {"name", "models", "offers"}
            and log["name"] == name
            and log["models"] == list(map(str, steps)),
            "different model identities",
        )
        # This second calculation sees every bit. Use the unbatched vote
        # position for each rejection and the cleanup position on approvals.
        plan = _plan(sizes, hits)
        initial = sum(rounded(t, cell[2]) for t, cell in enumerate(plan[0]))
        full += initial
        hurdle = [0] * len(sizes)

        def update(bits):
            for t, (a, b) in enumerate(spans):
                hurdle[t] = max(hurdle[t], bits.count(1, a, b) - 3 * sizes[t] // 100)

        update(hits[0])
        for i, (bits, cells, offer) in enumerate(
            zip(hits[1:], plan[1:], log["offers"], strict=True)
        ):
            blocker = next((t for t in order if not cells[t][0]), None)
            depths = [0] * len(sizes)
            if blocker is None:
                update(bits)
                depths = [rounded(t, c[2]) for t, c in enumerate(cells)]
                full += sum(depths)
            else:
                rejections += 1
                hidden = False
                for t in order:
                    depth = rounded(t, cells[t][1])
                    full += depth
                    if not hidden:
                        depths[t] = depth
                        hidden = t == blocker
                        continue
                    q = hurdle[t]
                    if not q:
                        require(depth == 0, "charged a free pass")
                        free += 1
                        continue
                    skipped += 1
                    n = sizes[t]
                    need = rounded(t, min(q, n - q + 1))
                    used, failed = _visit(bits, *spans[t], q, batch)
                    require(
                        need <= used == depth <= n and failed == (not cells[t][0]),
                        "prefix retrieval disagrees with decisive count",
                    )
                    hidden_fails += failed
                    cheapest += need
                    actual += used
                    worst += n
            bill = sum(depths) + (initial if i == 0 else 0)
            require(plain(offer) == plain([bill, hurdle, depths, blocker]), name + " altered log")
            seen += bill
    census = models * sum(sizes)
    require(seen + cheapest <= seen + actual == full <= seen + worst <= census, "acquisition sum")
    return dict(
        runs=len(sources),
        models=models,
        offers=models - len(sources),
        rejections=rejections,
        skipped=skipped,
        free=free,
        hidden_fails=hidden_fails,
        seen=seen,
        cheapest=cheapest,
        actual=actual,
        worst=worst,
        minimum=seen + cheapest,
        retrieved=full,
        maximum=seen + worst,
        census=census,
        census_extra=census - seen,
        repeated_vectors=models - len(vectors),
    )


def verify(root=v.ROOT, *, folder=None):
    """Audit the two logging experiments separately. Never pool their purchases."""
    root = Path(root)
    folder = Path(folder) if folder is not None else root / "censored"
    require(tuple(accumulate(SIZES, initial=0)) == tuple(v.OFFSETS), "overlapping task layout")
    result = {"large": {}, "small": {}}
    keys = set()
    for panel in ("fit", "test"):
        sources = [(name, steps, hits) for name, _, _, steps, hits, _ in history(root, panel)]
        ids = _keys(sources)
        require(keys.isdisjoint(ids), "model shared between panels")
        keys.update(ids)
        for logger, order in (("large", ORDER[::-1]), ("small", ORDER)):
            saved = read(folder / f"{logger}-{panel}.json.gz")
            expected = dict(panel=panel, sizes=SIZES, order=order, batch=64)
            require(type(saved) is dict and "runs" in saved, "missing log")
            runs = saved.pop("runs")
            require(plain(saved) == plain(expected), "changed logging configuration")
            result[logger][panel] = price(SIZES, order, sources, runs)
        require(
            result["large"][panel]["retrieved"] == result["small"][panel]["retrieved"],
            "full retrieval depends on logging order",
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=v.ROOT)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = verify(args.root, folder=args.folder)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("All fixed order bills, in answers. Extra bounds exclude the original log.")
        for name, studies in report.items():
            for split, stats in studies.items():
                print(
                    f"{name:5s} {split:4s}  seen {stats['seen']:,}  "
                    f"extra {stats['cheapest']:,} <= {stats['actual']:,} <= {stats['worst']:,}  "
                    f"retrieved {stats['retrieved']:,}  census {stats['census']:,}"
                )
