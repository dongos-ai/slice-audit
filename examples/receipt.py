"""Private adaptive run with an offline replay. Keep receipts inside the auditor."""

import numpy as np
from sliceaudit.least import audit_least
from sliceaudit.receipt import LeastReceipt


def main():
    reports = []
    history = []
    sizes = (512, 1024)
    groups = (np.arange(512) // 16, np.arange(1024) // 32)

    def choose(incumbent, verdicts):
        if not verdicts:
            return "trial-1"
        # The challenger can use the last permitted report on the second task.
        return f"trial-{len(verdicts) + 1}-group-{reports[-1][1]}"

    def score(model, ids):
        history.append((model, len(ids)))
        if model == "trial-1":
            return np.zeros(len(ids), dtype=bool)
        if model.startswith("trial-2"):
            return ids < 512
        return np.ones(len(ids), dtype=bool)

    receipt = audit_least(
        sizes,
        "base",
        4,
        choose,
        score,
        groups=groups,
        count=32,
        depth=256,
        anchor=True,
        disclose=reports.append,
        record=True,
    )
    # Simulate passing bytes between two trusted components. No disk or network.
    private_bytes = receipt.to_bytes()
    audited = LeastReceipt.from_bytes(private_bytes)
    assert audited.replay() == receipt.offers
    expected = sum(n for _, n in history)
    assert sum(r.paid for r in receipt.offers) == expected
    assert len(reports) == len(receipt.offers) == 4
    print(f"Auditor only. Replayed {len(receipt.offers)} offers and {expected} paid answers.")
    print("Kept the unused plan and replies private. The chooser received marks and verdicts.")


if __name__ == "__main__":
    main()
