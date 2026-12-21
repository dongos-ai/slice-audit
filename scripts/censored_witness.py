"""Replay extremal completions of first-failure logs through RecordSession.

Only cells entirely hidden after a rejection may change. The upper fill and
the all-fail fill are each shared across every planned order. The cheapest
fill can depend on the target order. All fills are retrospective examples
on one fixed sequence of challengers. No completed answer is used to fit.
"""

import argparse
from itertools import accumulate
from pathlib import Path

import numpy as np

from scripts.censored_bound import verify_prices
from scripts.censored_study import fit, read
from src.record_session import RecordSession
from verify_ordering import inputs, manifest, p, plain, sealed
from verify_peaks import require


def _score(sizes, order, batch, models, answers):
    """Read the actual batches through the public scoring interface."""
    session = RecordSession(sizes, models[0], suite="completion", task_order=order, batch=batch)
    responses = dict(zip(models, answers, strict=True))
    paid = 0

    def callback(name, ids):
        nonlocal paid
        paid += len(ids)
        return responses[name][ids]

    log = []
    for model in models[1:]:
        offer = session.offer(model, callback)
        require(paid == session.paid, "callback count differs from Record bill")
        log.append((offer.paid, session.thresholds, offer.depths, offer.failed_task))
    return log


def _cheapest_stop(sizes, order, batch, hidden, q, depths, failed):
    """Price the suffix backwards, keeping its first failure on a cheapest path."""
    stop, remaining = failed, depths[failed]
    for task in reversed(order[: order.index(failed)]):
        if task not in hidden:
            remaining += depths[task]
            continue
        n = sizes[task]
        # q hits suffice to pass. The (n-q+1)st miss forces failure.
        pass_cost = min(n, batch * (1 + (q[task] - 1) // batch))
        fail_cost = min(n, batch * (1 + (n - q[task]) // batch))
        if fail_cost <= pass_cost + remaining:
            stop, remaining = task, fail_cost
        else:
            remaining += pass_cost
    return stop


def _fill(original, sizes, logging, rows, batch, mode, order=None):
    """Make a concrete Boolean matrix before issuing any new requests."""
    answers = original.copy()
    offsets = tuple(accumulate(sizes, initial=0))
    for i, (_, q, depths, f) in enumerate(rows, 1):
        if f is None:
            continue
        hidden = {t for t in logging[logging.index(f) + 1 :] if q[t] > 0}
        stop = None
        if mode == "lower":
            stop = _cheapest_stop(sizes, order, batch, hidden, q, depths, f)
        for t in hidden:
            require(depths[t] == 0, "tried to change a logged cell")
            cell = answers[i, offsets[t] : offsets[t + 1]]
            if mode == "upper":
                cell[:] = False
                cell[-q[t] :] = True  # Last required hit is the final answer.
            elif mode == "changes":
                cell[:] = False
            elif mode == "lower":
                cell[:] = t != stop
            else:
                raise ValueError("unknown fill")
    answers.setflags(write=False)
    return answers


def witness(sizes, logging, batch, models, hits, rows, orders):
    """Check one trajectory. Return [minimum, maximum, changed blockers] per plan."""
    sizes, logging = tuple(sizes), tuple(logging)
    plans = {name: tuple(order) for name, order in orders.items()}
    expected = verify_prices(sizes, logging, rows, plans, batch)["prices"]
    unique = tuple(dict.fromkeys(plans.values()))
    original = np.frombuffer(b"".join(hits), dtype=np.bool_).reshape(len(models), sum(sizes))
    observed = _score(sizes, logging, batch, models, original)
    require(plain(observed) == plain(rows), "archive differs from partial log")
    offsets = tuple(accumulate(sizes, initial=0))

    def replay(mode, selected):
        answers = _fill(original, sizes, logging, observed, batch, mode, selected[0])
        # Equal visible bits are stronger than an equal bill and verdict.
        require(np.array_equal(answers[0], original[0]), "changed initial model")
        for i, (_, _, depths, _) in enumerate(observed, 1):
            for t, d in enumerate(depths):
                if d:
                    prefix = slice(offsets[t], offsets[t] + d)
                    require(
                        np.array_equal(answers[i, prefix], original[i, prefix]), "changed prefix"
                    )
        logged = _score(sizes, logging, batch, models, answers)
        require(logged == observed, "completion changed the logging transcript")
        result = {}
        for order in selected:
            planned = logged if order == logging else _score(sizes, order, batch, models, answers)
            cost = changes = 0
            for old, new in zip(observed, planned, strict=True):
                bill, q, depths, f = old
                paid, updated, queries, first = new
                require(q == updated, "changed threshold path")
                if f is None:
                    require(new == old, "approval changed")
                else:
                    require(first is not None, "rejection became approval")
                    require(bill - sum(depths) == paid - sum(queries), "initial charge drift")
                    if mode == "upper":
                        require(f == first, "all-pass fill changed first failure")
                    elif mode == "changes":
                        suffix = logging[logging.index(f) + 1 :]
                        blocker = next(t for t in order if t == f or (t in suffix and q[t]))
                        require(first == blocker, "wrong attainable first failure")
                    changes += first != f
                cost += paid
            result[order] = changes if mode == "changes" else cost
        return result

    upper = replay("upper", unique)
    changes = replay("changes", unique)
    lower = {order: replay("lower", [order])[order] for order in unique}
    attained = {n: [lower[t], upper[t], changes[t]] for n, t in plans.items()}
    require(attained == expected, "completion missed a claimed endpoint")
    return attained


def _source(root, panel):
    if panel == "test":
        return sorted(inputs(root / "ordering_inputs")[0])
    runs = [
        row
        for folder, mixes in (("decision_inputs", p.v.MIXTURES), ("peak_inputs", p.NEW_MIXES))
        for row in p.panel_runs(root / folder, mixes)
    ]
    require(plain(manifest(runs)) == plain(sealed()["runs"]), "training input drift")
    return sorted(runs)


def verify(root, folder):
    """Validate both training selections before opening any full answer arrays."""
    plans = {}
    logs = {}
    for logger, order in (("large", p.ORDER[::-1]), ("small", p.ORDER)):
        train = read(folder / f"{logger}-fit.json.gz")
        locked = read(folder / f"{logger}-plan.json.gz")
        require(plain(fit(train)) == plain(locked), "plan differs from training log")
        plans[logger] = {**locked["plans"], "logger": list(order)}
        logs[logger] = {"fit": train, "test": read(folder / f"{logger}-test.json.gz")}

    report = {}
    for panel in ("fit", "test"):
        data = _source(root, panel)
        for logger, orders in plans.items():
            log = logs[logger][panel]
            require(
                log["panel"] == panel
                and plain(log["order"]) == plain(orders["logger"])
                and plain(log["sizes"]) == plain(p.SIZES)
                and log["batch"] == 64,
                "logging configuration changed",
            )
            totals = {name: [0, 0, 0] for name in orders}
            for run, saved in zip(data, log["runs"], strict=True):
                name, _, _, steps, hits, _ = run
                models = list(map(str, steps))
                require(saved["name"] == name and saved["models"] == models, "model order drift")
                result = witness(
                    p.SIZES, orders["logger"], 64, models, hits, saved["offers"], orders
                )
                for key, triple in result.items():
                    for j, value in enumerate(triple):
                        totals[key][j] += value
            report[f"{logger}/{panel}"] = totals
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for label, entries in verify(args.root, args.folder).items():
        for name, (lo, hi, changes) in entries.items():
            print(f"{label} {name}  [{lo}, {hi}]  {changes} possible first-failure changes")
