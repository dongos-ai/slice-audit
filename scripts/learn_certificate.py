"""Replay optimistic fixed-order learning from partial Record receipts.

Before each round, minimize the pooled lower price in lexicographic order.
Buy decisive prefixes only on that selected order up to its first failure
on each rejection. If that bill equals the pre-purchase lower bound, no
order can be better and no earlier order can tie. These transcripts prove
the chosen order and the actual purchases, not a minimum acquisition cost.

The learner below receives only logs and a batch reader. A subsequent
full-information check prices every permutation without the learner.
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import accumulate, permutations
import json
from math import factorial
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.order_prices import costs  # noqa: E402
from verify_censored import history, recover  # noqa: E402
from verify_peaks import ORDER, SIZES, plain, read, require, v  # noqa: E402
from verify_trajectories import unique_fields  # noqa: E402


class _Lower:
    """All k! lower prices in lexicographic order, stored as differences.

    Each cell is a pair of cheapest pass and fail depths. An impossible
    outcome costs more than all tasks together. For a given prefix, track
    the cheapest failure so far and the bill if every task so far passes.
    If the latter plus even the cheapest remaining failure cannot improve
    the former, all permutations of the suffix have the same price.
    """

    def __init__(self, sizes, fixed):
        k = len(sizes)
        self.inf = sum(sizes) + 1
        self.orders = tuple(permutations(range(k)))
        self.changes = [fixed] + [0] * len(self.orders)
        self.full = (1 << k) - 1
        self.children = [
            [(i, mask ^ (1 << i)) for i in range(k) if mask & (1 << i)]
            for mask in range(self.full + 1)
        ]
        self.width = [factorial(max(0, len(c) - 1)) for c in self.children]

    def update(self, changes):
        """Remove superseded row costs and add their replacements, grouping ties."""
        delta = self.changes
        for row, count in changes.items():
            if not count:
                continue
            cheapest = [self.inf]
            for children in self.children[1:]:
                t, rest = children[0]
                cheapest.append(min(row[t][1], cheapest[rest]))

            def walk(mask, first, paid, best):
                width = self.width[mask]
                for t, rest in self.children[mask]:
                    passed, failed = row[t]
                    stop = min(best, paid + failed)
                    through = paid + passed
                    if through + cheapest[rest] >= stop:
                        delta[first] += count * stop
                        delta[first + width] -= count * stop
                    else:
                        walk(rest, first, through, stop)
                    first += width

            walk(self.full, 0, 0, self.inf)
        bills = list(accumulate(delta[:-1]))
        low = min(bills)
        return self.orders[bills.index(low)], low


def _rows(log, sizes, batch, inf):
    """Build only rejection cells. Initialization and approvals have fixed prices."""
    order = tuple(log["order"])
    require(
        all(type(t) is int for t in order) and sorted(order) == list(range(len(sizes))), "order"
    )
    fixed = seen = 0
    blocks = []
    for r, run in enumerate(log["runs"]):
        for model, offer in zip(run["models"][1:], run["offers"], strict=True):
            paid, q, depth, f = offer
            seen += paid
            if f is None:
                fixed += paid
                continue
            fixed += paid - sum(depth)
            require(len(q) == len(depth) == len(order) and f in order, "rejection fields")
            cells = [None] * len(order)
            hidden = False
            for t in order:
                n = sizes[t]
                if t == f:
                    cells[t] = (inf, depth[t])
                    hidden = True
                elif not hidden or q[t] == 0:
                    cells[t] = (depth[t], inf)
                else:
                    require(0 < q[t] <= n and depth[t] == 0, "invalid hidden task")
                    # Earliest passing batch and earliest failing batch.
                    cells[t] = (
                        min(n, batch * (1 + (q[t] - 1) // batch)),
                        min(n, batch * (1 + (n - q[t]) // batch)),
                    )
            blocks.append((r, model, q, cells))
    return fixed, seen, blocks


def replay(log, ask):
    """Use only logged data and ask(run, challenger, first, count) -> bytes of 0/1."""
    sizes, batch = tuple(log["sizes"]), log["batch"]
    require(
        1 <= len(sizes) <= 8
        and all(type(n) is int and n > 0 for n in sizes)
        and type(batch) is int
        and 1 <= batch <= 64,
        "invalid task configuration",
    )
    inf = sum(sizes) + 1
    offsets = tuple(accumulate(sizes, initial=0))
    fixed, seen, blocks = _rows(log, sizes, batch, inf)
    table = _Lower(sizes, fixed)
    changes = Counter(tuple(row) for _, _, _, row in blocks)
    digest = sha256()
    calls = cells = extra = 0
    rounds = []

    def resolve(run, model, t, q):
        nonlocal calls, cells, extra
        cells += 1
        n = sizes[t]
        hits = 0
        for pos in range(0, n, batch):
            first = offsets[t] + pos
            length = min(batch, n - pos)
            bits = ask(run, model, first, length)
            require(
                type(bits) is bytes and len(bits) == length and max(bits) <= 1,
                "invalid batch response",
            )
            record = [run, model, first, length, "".join(map(str, bits))]
            digest.update((json.dumps(record, separators=(",", ":")) + "\n").encode("utf8"))
            calls += 1
            extra += length
            hits += bits.count(1)
            end = pos + length
            if hits >= q:
                return end, inf
            if hits + n - end < q:
                return inf, end
        raise ValueError("unresolved full cell")

    while True:
        order, lower = table.update(changes)
        changes.clear()
        before = extra
        bill = fixed
        for run, model, q, row in blocks:
            old = tuple(row)
            for t in order:
                if inf not in row[t]:
                    row[t] = resolve(run, model, t, q[t])
                passed, failed = row[t]
                if failed != inf:
                    bill += failed
                    break
                bill += passed
            if tuple(row) != old:
                changes[old] -= 1
                changes[tuple(row)] += 1
        rounds.append([list(order), lower, bill, extra - before])
        if bill == lower:
            break
        require(bill > lower and extra > before, "unexplained learning gap")
    proof = dict(
        order=list(order), total=bill, extra=extra, rounds=rounds, calls_sha256=digest.hexdigest()
    )
    return proof, dict(cells=cells, calls=calls, seen=seen, acquired=seen + extra)


def necessary(log, runs, order):
    """Every exact answer must resolve hidden cells reached by the true winner.

    Use complete reference paths only after recording the learned optimum.
    Earlier tasks can stay fixed. At any unresolved visited cell two possible
    last bits give an n-item pass and an n-item failure. After the pass,
    reaching a failure still costs at least one answer, since the original
    positive-cost blocker lies later in the winning order.
    """
    floor = cells = 0
    for run, fully_scored in zip(log["runs"], runs, strict=True):
        for (_, q, depths, f), model in zip(run["offers"], fully_scored, strict=True):
            if f is None:
                require(not model.failures, "unexpected approval")
                continue
            for t in order:
                if q[t] and not depths[t]:
                    require(model.visits[t] > 0, "missing reference depth")
                    floor += model.visits[t]
                    cells += 1
                if model.failures & (1 << t):
                    break
            else:
                raise ValueError("no blocker despite a recorded rejection")
    return cells, floor


def _read(path):
    require(0 < path.stat().st_size <= 2_000_000, "certificate size")
    return json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique_fields)


def _check(log, saved, sources, logger, panel):
    order = ORDER if logger == "small" else ORDER[::-1]
    expected = dict(order=order, panel=panel, sizes=SIZES, batch=64)
    require(
        type(log) is dict
        and set(log) == {*expected, "runs"}
        and plain({k: log[k] for k in expected}) == plain(expected),
        "changed logging configuration",
    )
    answers = []
    for run, (name, _, _, steps, bits, _) in zip(log["runs"], sources, strict=True):
        models = list(map(str, steps))
        require(
            set(run) == {"name", "models", "offers"}
            and run["name"] == name
            and run["models"] == models
            and len(set(models)) == len(models),
            "different models",
        )
        answers.append(dict(zip(models, bits, strict=True)))

    def read_batch(index, challenger, first, length):
        return answers[index][challenger][first : first + length]

    proof, stats = replay(log, read_batch)
    proof.update(panel=panel, logger=logger)
    require(plain(proof) == plain(saved), f"{logger}/{panel} certificate mismatch")
    return {**proof, **stats}


def verify(root=v.ROOT, *, folder=None):
    root = Path(root)
    folder = Path(folder) if folder is not None else root / "learning"
    report = {"large": {}, "small": {}}
    for panel in ("fit", "test"):
        sources = history(root, panel)
        logs = {}
        for logger in report:
            name = f"{logger}-{panel}.json"
            logs[logger] = read(root / "censored" / (name + ".gz"))
            report[logger][panel] = _check(
                logs[logger], _read(folder / name), sources, logger, panel
            )

        # Only now score full rows. Check both the original partial logs
        # and all intermediate realized prices, including the tie break.
        full = costs(SIZES, (data[4] for data in sources))
        bills = dict(full.prices())
        require(len(bills) == factorial(len(SIZES)), "missing full-information order")
        best = min(bills, key=lambda seq: (bills[seq], seq))
        tied = sum(value == bills[best] for value in bills.values())
        for logger, log in logs.items():
            for run, data in zip(log["runs"], sources, strict=True):
                require(plain(run["offers"]) == plain(recover(data[4], log["order"])), "wrong log")
            result = report[logger][panel]
            for seq, _, value, _ in result["rounds"]:
                require(bills[tuple(seq)] == value, "incorrect realized price")
            require(
                tuple(result["order"]) == best
                and result["total"] == bills[best]
                and result["seen"] == bills[tuple(log["order"])],
                "different full optimum or logger price",
            )
            result["tied"] = tied
            cells, floor = necessary(log, full._runs, best)
            require(
                floor <= result["extra"] and cells <= result["cells"], "acquisition below floor"
            )
            result["necessary_answers"] = floor
            result["necessary_cells"] = cells
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=v.ROOT)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = verify(args.root, folder=args.folder)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for name, groups in result.items():
            for panel, stats in groups.items():
                print(
                    f"{name:5} {panel:4}  optimum {stats['total']:,}  "
                    f"extra {stats['extra']:,} answers in {stats['calls']:,} calls, "
                    f"{stats['cells']:,} cells, {len(stats['rounds'])} rounds"
                )
