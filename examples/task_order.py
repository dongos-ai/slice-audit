"""Learn one order on a constructed history, then freeze it for new offers."""

import numpy as np
from sliceaudit.peak import audit_peaks
from sliceaudit.task_order import fit_order


def main():
    sizes = (1, 1, 1)
    # Each task has a single question. A and B fail together on two offers.
    # Once A has passed, checking C first can save a question.
    history = np.array(
        [[1, 1, 1], [0, 0, 1], [0, 0, 1], [1, 1, 0]], dtype=bool
    )
    plan = fit_order(sizes, [history])
    print("Training totals including the initial model")
    for label, order, paid in (
        ("Optimal", plan.order, plan.total),
        ("Greedy", plan.greedy, plan.greedy_total),
    ):
        print(label, " ".join("ABC"[t] for t in order), paid, "answers")

    # On this separate stream B fails alone. Keep both orders frozen and
    # compare them on exactly the same challengers, with no shared purchases.
    new = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=bool)

    def choose(incumbent, decisions):
        return str(len(decisions) + 1)

    def score(name, ids):
        return new[int(name), ids]

    print("New offers with a different failure pattern")
    for label, order in (("Fitted", plan.order), ("Greedy", plan.greedy)):
        records = audit_peaks(
            sizes, "0", len(new) - 1, choose, score, policy="record", task_order=order
        )
        print(label, [r.decision for r in records], sum(r.paid for r in records), "answers")


if __name__ == "__main__":
    main()
