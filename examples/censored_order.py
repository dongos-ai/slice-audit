"""Fit from short Record logs, without supplying the missing answers."""

import numpy as np
from sliceaudit.censored_order import CensoredOrder
from sliceaudit.record_session import RecordSession


def main():
    sizes, logged = (1, 1, 1), (0, 1, 2)
    session = RecordSession(sizes, "base", suite="toy-abc", task_order=logged)
    fit = CensoredOrder(sizes, logged)
    # Each task has one question. No B or C answer exists for the first
    # challenger. Indexing either one in this example would raise an error.
    available = {
        "base": (1, 1, 1),
        "first": (0,),
        "second": (1, 1, 0),
        "third": (1, 1, 0),
        "fourth": (1, 1, 0),
    }

    def score(name, ids):
        return np.asarray(available[name], dtype=bool)[ids]

    for name in ("first", "second", "third", "fourth"):
        receipt = session.offer(name, score)
        fit.add(receipt, session.thresholds)

    print("Policy      Order   Paid answers   Possible first-failure changes")
    for policy, order in (
        ("Logged", logged),
        ("Minimax", fit.fit()),
        ("Preserve", fit.fit(preserve=True)),
    ):
        low, high, changed = fit.price(order)
        labels = "".join("ABC"[t] for t in order)
        bill = str(low) if low == high else f"{low} to {high}"
        print(f"{policy:11} {labels:7} {bill:14} {changed}")


if __name__ == "__main__":
    main()
