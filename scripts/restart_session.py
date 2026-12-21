"""Restart Record after every offer on the four frozen transfer orders.

This is an in-memory continuity check. It compares actual request boundaries
and IDs, full-score truth and deposited bills. It does not time persistence.
"""

import argparse
from bisect import bisect_right
from collections import Counter
from itertools import accumulate
from pathlib import Path

import numpy as np

from scripts.ordering_study import BATCH, METHODS, SIZES, SUITE, orders
from src.peak import audit_peaks
from src.record_session import RecordSession
from verify_ordering import inputs, sealed
from verify_peaks import plain, read, require


def check_order(sizes, names, hits, order, batch, rows, *, suite):
    """Compare one uninterrupted path with a new session at every boundary."""
    sizes, order = tuple(sizes), tuple(order)
    cuts = tuple(accumulate(sizes, initial=0))
    n = len(names)
    require(n >= 2 and len(rows) == n - 1, suite + " offer count")
    require(hits.dtype == np.bool_ and hits.shape == (n, cuts[-1]), suite + " answer table")
    scores = dict(zip(names, hits, strict=True))
    counts = np.add.reduceat(hits, cuts[:-1], axis=1, dtype=np.int64)
    traces = []

    def choose(incumbent, decisions):
        traces.append([])
        return names[len(decisions) + 1]

    def uninterrupted(model, ids):
        traces[-1].append((model, ids.tobytes()))
        return scores[model][ids]

    config = dict(task_order=order, batch=batch)
    reference = audit_peaks(
        sizes, names[0], n - 1, choose, uninterrupted, policy="record", **config
    )
    session = RecordSession(sizes, names[0], suite=suite, **config)
    incumbent = names[0]
    peak = counts[0].copy()
    prior = None
    depths = [[0] * len(sizes)]
    paid = switches = calls = largest = 0

    def restart(current, index):
        nonlocal largest
        data = current.to_bytes()
        largest = max(largest, len(data))
        resumed = RecordSession.from_bytes(data, suite=suite)
        thresholds = (
            None
            if not index
            else tuple(
                max(0, int(best) - 3 * size // 100) for best, size in zip(peak, sizes, strict=True)
            )
        )
        require(
            resumed.to_bytes() == data
            and resumed.sizes == sizes
            and resumed.task_order == order
            and resumed.batch == batch
            and resumed.incumbent == incumbent
            and resumed.thresholds == thresholds
            and resumed.paid == paid
            and resumed.offers == index,
            f"{suite} boundary {index} state",
        )
        return resumed

    session = restart(session, 0)
    for i, (expected, trace, archived) in enumerate(zip(reference, traces, rows, strict=True), 1):
        label = f"{suite} offer {i}"
        pending = iter(trace)
        depths.append([0] * len(sizes))
        charge = changes = 0

        def score(model, ids):
            nonlocal prior, charge, changes, calls
            require(next(pending, None) == (model, ids.tobytes()), label + " request order")
            require(model == names[i] or (i == 1 and model == names[0]), label + " revisit")
            require(ids.dtype == np.int64 and ids.ndim == 1 and len(ids), label + " ID vector")
            g = bisect_right(cuts, int(ids[0])) - 1
            require(0 <= g < len(sizes), label + " task index")
            cursor = depths[0 if model == names[0] else i]
            start = cuts[g] + cursor[g]
            end = min(start + batch, cuts[g + 1])
            require(np.array_equal(ids, np.arange(start, end)), label + " prefix")
            cursor[g] += len(ids)
            changes += int(prior is not None and prior != model)
            prior = model
            charge += len(ids)
            calls += 1
            return scores[model][ids]

        row = session.offer(names[i], score)
        require(next(pending, None) is None, label + " missing request")
        failed = next(
            (g for g in order if 100 * (int(peak[g]) - int(counts[i, g])) > 3 * sizes[g]), None
        )
        if failed is None:
            incumbent = names[i]
            peak = np.maximum(peak, counts[i])
        decision = "ship" if failed is None else "block"
        for result in (expected, row):
            require(
                result.decision == decision
                and result.failed_task == failed
                and result.challenger == names[i]
                and result.next_incumbent == incumbent
                and result.paid == charge,
                label + " verdict, promotion or charge",
            )
        paid += charge
        switches += changes
        require(
            row.depths == tuple(depths[-1])
            and expected.depths == tuple(map(tuple, depths))
            and paid == sum(map(sum, depths)),
            label + " cumulative depths or bill",
        )
        receipt = dict(
            decision=decision, failed_task=failed, paid=charge, depths=depths, switches=changes
        )
        require(plain(receipt) == plain(archived), label + " deposited ledger")
        session = restart(session, i)
    return dict(
        runs=1,
        offers=n - 1,
        restores=n,
        calls=calls,
        paid=paid,
        switches=switches,
        largest_bytes=largest,
    )


def verify(root):
    """Require the sealed design and exact transfer panel before replay."""
    root = Path(root)
    sealed()
    fixed = orders()
    runs, _ = inputs(root / "ordering_inputs")
    folder = root / "ordering"
    require({p.name for p in folder.iterdir()} == {r[0] + ".json.gz" for r in runs}, "receipt set")
    totals = {key: Counter() for key in METHODS}
    for name, _, _, steps, bits, _ in runs:
        record = read(folder / (name + ".json.gz"))
        require(
            set(record) == {"run", "steps", "audits"}
            and record["run"] == name
            and plain(record["steps"]) == plain(steps)
            and set(record["audits"]) == set(METHODS),
            name + " recorded run, steps or orders",
        )
        hits = np.frombuffer(b"".join(bits), dtype=np.bool_).reshape(len(steps), -1)
        names = tuple(map(str, steps))
        for key, order in fixed.items():
            row = check_order(
                SIZES,
                names,
                hits,
                order,
                BATCH,
                record["audits"][key],
                suite=f"{SUITE}/{name}/{key}",
            )
            total = totals[key]
            total["largest_bytes"] = max(total["largest_bytes"], row.pop("largest_bytes"))
            total.update(row)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    totals = verify(parser.parse_args().results)
    print("order     runs  offers  restores  requests      answers  switches  max snapshot bytes")
    for method, t in totals.items():
        print(
            f"{method:8} {t['runs']:5} {t['offers']:7} {t['restores']:9} {t['calls']:9,}"
            f" {t['paid']:12,} {t['switches']:9,} {t['largest_bytes']:19,}"
        )


if __name__ == "__main__":
    main()
