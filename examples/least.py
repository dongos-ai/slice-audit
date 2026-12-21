"""A release team uses its first five-bit report to select a challenger.

Constructed menu. Reproduce one path with fixed public seeds, then omit the
seeds argument to use private draws. Only an isolated auditor sees the bill.
"""

import numpy as np
from sliceaudit.least import audit_least


def main():
    reports = []

    def choose(incumbent, verdicts):
        # The chooser cannot see how many questions were asked.
        if not verdicts:
            return "another-perfect-model"
        return str(reports[-1][0])

    def score(name, ids):
        if name in ("reference", "another-perfect-model"):
            return np.ones(len(ids), dtype=bool)
        # Every member of this fixed menu misses 62 out of 2,048.
        return (ids // 64 != int(name)) | (ids % 64 >= 62)

    records = audit_least(
        (2048,), "reference", 2, choose, score, groups=[np.arange(2048) // 64],
        count=32, depth=256, disclose=reports.append, seeds=(327,519,813),
    )
    for i, (row, report) in enumerate(zip(records, reports, strict=True), 1):
        print(f"Offer {i}  {row.challenger}  {row.audit.outcome}  next report {report[0]}")
    print(f"Auditor only. Offer 2 reused {records[1].reused} and paid for {records[1].paid}.")
    print("The census would block the second model. This is one draw.")


if __name__ == "__main__":
    main()
