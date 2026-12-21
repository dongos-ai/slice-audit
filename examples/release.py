"""Use the installed audit adapter on a real published checkpoint transition."""

from pathlib import Path

import numpy as np
from sliceaudit.session import AuditPlan


def main():
    panel = Path(__file__).resolve().parents[1] / "results/checkpoints/dclm-baseline-750M-14.npz"
    with np.load(panel) as a:
        i, j = (list(a["steps"]).index(s) for s in (26250, 27500))
        previous, candidate = a["hits"][[i, j]]
        tasks = dict(zip(a["tasks"].tolist(), a["sizes"].tolist(), strict=True))
    plan = AuditPlan(tasks, previous, attempts=4)

    def score(ids):
        # Counterfactual cost replay. For live use replace this function with
        # evaluation of the requested IDs, returning True for a wrong answer.
        return {k: not candidate[k] for k in ids}

    result = plan.run(score, seed=20012, max_items=10000)
    print("decision", result.decision, result.reason, result.task)
    print("asked", result.requested, "of", len(candidate), "questions")
    print("full gate", plan.rule.vote(~candidate))
    if result.decision != "unresolved":
        plan.replay(result)
        print("verified the recorded decision without calling the candidate again")


if __name__ == "__main__":
    main()
