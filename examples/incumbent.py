"""Walk the same partial answer cache through rejections and disclosures.

Run from the project checkout after installing the local sliceaudit package.
This reads archived AI2 correctness bits. No models are released.
"""

from pathlib import Path

import numpy as np
from sliceaudit.chain import replay_seed
from sliceaudit.incumbent import audit_phases


def main():
    root = Path(__file__).resolve().parents[1]
    archive = root / "results/decision_inputs/falcon-with-cc-1B-5.npz"
    with np.load(archive, allow_pickle=False) as z:
        keys = tuple(map(str, z["steps"]))
        sizes = tuple(map(int, z["sizes"]))
        answers = dict(zip(keys, z["hits"], strict=True))

    def choose(incumbent, verdicts):
        # The controller gets no stopping depth or order within a phase.
        return keys[1 + len(verdicts)]

    def score(model, ids):
        # The auditor alone owns this function. True means correct.
        return answers[model][ids]

    def report(records):
        # Called at a declared boundary only. In a live system the new
        # order must be independent of all information made available here.
        print(f"Closed {len(records)} offers with {sum(x.paid for x in records):,} purchases")

    cuts = tuple(range(4, len(keys) - 1, 4))
    records = audit_phases(
        sizes,
        keys[0],
        len(keys) - 1,
        choose,
        score,
        boundaries=cuts,
        disclose=report,
        # Public seeds are for reproducing this fixed historical simulation.
        # Omit them for new work.
        seeds=[replay_seed("release/" + archive.stem, 16, i) for i in (0,) + cuts],
    )
    print(f"{len(records)} offers, {sum(r.audit.outcome == 'block' for r in records)} blocks")
    print(
        f"{sum(r.paid for r in records):,} paid answers, {sum(r.reused for r in records):,} reused"
    )
    print("Final simulated incumbent", records[-1].next_incumbent)


if __name__ == "__main__":
    main()
