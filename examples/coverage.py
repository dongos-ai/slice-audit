"""Two offers with an adaptive challenger chosen from a planned coverage report.

Constructed answers. All 32 possible challengers lose 62 of the 2,048 questions.
The displayed seed values are for replaying this example. Omit the seeds in a
live run and isolate both the random source and scorer from model selection.
"""

import numpy as np
from sliceaudit.coverage import audit_coverage


def main():
    labels = tuple(i // 64 for i in range(2048))
    reports = []

    def report(words):
        # Read exactly 256 planned group labels. No stopping information.
        first_window = words[0][:256]
        reports.append(tuple(first_window.count(g) for g in range(32)))

    def choose(incumbent, verdicts):
        if not verdicts:
            return "another-perfect-model"
        counts = reports[0]
        return str(min(range(32), key=counts.__getitem__))

    def score(name, ids):
        if name in ("reference", "another-perfect-model"):
            return np.ones(len(ids), dtype=bool)
        group = int(name)
        return (ids // 64 != group) | (ids % 64 >= 62)

    runs = audit_coverage(
        (2048,),
        "reference",
        2,
        choose,
        score,
        groups=(labels,),
        disclose=report,
        seeds=(519, 327, 813),
    )
    chosen = int(runs[1].challenger)
    print(f"Chose the model failing on the first 62 items of group {chosen}.")
    print("Planned slots in the first 256 positions:", [r[chosen] for r in reports])
    for i, offer in enumerate(runs, 1):
        print(f"Offer {i}  {offer.audit.outcome}  {offer.reused} reused  {offer.paid} paid")
    print("The census blocks the second challenger. One replay is not a probability bound.")


if __name__ == "__main__":
    main()
