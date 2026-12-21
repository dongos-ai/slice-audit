"""Two constructed Record logs. What does learning an optimal order cost?"""

import numpy as np
from sliceaudit.acquisition import acquire
from sliceaudit.batch_order import learn_batches
from sliceaudit.learn_order import learn_order
from sliceaudit.record_session import RecordSession


def one_answer():
    """Certify the optimum even though one alternative price remains unknown."""
    sizes, order = (1, 1, 1), (0, 1, 2)
    session = RecordSession(sizes, "base", suite="three", task_order=order)
    logged = {
        "base": (1, 1, 1),
        "x": (0,),  # A fails, so B and C went unmeasured.
        "y": (1, 1, 0),
        "z": (1, 1, 0),
        "w": (1, 1, 0),
    }
    history = []
    for name in ("x", "y", "z", "w"):
        row = session.offer(name, lambda model, ids: np.asarray(logged[model], dtype=bool)[ids])
        history.append((row, session.thresholds))
    all_prices = acquire(sizes, order, *history[0])
    assert all_prices.best == all_prices.worst == 2
    requests = []

    def ask(run, model, ids):
        # C also fails on x. Deliberately supply no answer at all for B on x.
        requests.append((run, model, ids.tolist()))
        assert requests == [(0, "x", [2])]
        return np.array([False])

    plan = learn_order(sizes, order, (history,), ask)
    assert plan.order == (2, 0, 1) and plan.total == 7 and plan.extra == 1
    print("Logged bill", session.paid, "cheapest bill", plan.total, "order", plan.order)
    print("New answers for this decision", plan.extra, "for every price", all_prices.best)


def one_batch():
    """The first batch rules out a tie before it determines whether A passes."""
    sizes, order = (2100, 64), (1, 0)  # B before A
    session = RecordSession(sizes, "base", suite="two", task_order=order)

    def logged(model, ids):
        if model == "base":
            return ids < 2102  # All 2,100 hits on A and the first two on B.
        assert model == "x" and np.all(ids >= 2100)
        return np.zeros(len(ids), dtype=bool)  # B fails. A is never requested.

    row = session.offer("x", logged)
    assert session.thresholds == (2037, 1) and row.depths == (0, 64)
    histories = [[(row, session.thresholds)]]

    # Start each search from the same log with no purchases carried over.
    def buy(run, model, ids):
        assert (run, model) == (0, "x") and np.all(ids < 2100)
        return np.ones(len(ids), dtype=bool)

    def first_only(run, model, ids):
        # One hit already rules out losing A in 64 questions. Waiting for
        # 2,037 hits would answer a question the order search can skip.
        assert np.array_equal(ids, np.arange(64))
        return buy(run, model, ids)

    sweep = learn_order(sizes, order, histories, buy)
    vote = learn_batches(sizes, order, histories, buy, reconsider="vote")
    batch = learn_batches(sizes, order, histories, first_only)
    assert sweep.order == vote.order == batch.order == order
    assert sweep.total == vote.total == batch.total == session.paid == 2228
    assert sweep.extra == vote.extra == 2048 and vote.rounds == 32
    assert batch.extra == 64 and batch.rounds == 1
    print("B first wins at", batch.total, "answers including initialization.")
    print("Extra answers to prove it")
    print("  Recheck after the task vote", vote.extra, "in", vote.rounds, "calls")
    print("  Recheck after each batch", batch.extra, "in", batch.rounds, "call")


def main():
    one_answer()
    one_batch()


if __name__ == "__main__":
    main()
