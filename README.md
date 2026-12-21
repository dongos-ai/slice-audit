# Slice Audit

**Is it worth proving the cheapest order for model evaluations?**

An evaluator checks eight tasks, stopping at the first accuracy drop of more than three percentage points below a task’s best approved score. How should it order the tasks when the log omits the ones it skipped?

In an AI2 DataDecide replay, proving which of 40,320 orders was cheapest across 35 training runs and calculating its exact cost took **1,764,124 extra answers**. On 208 smaller-model runs, that order saved just **202,612** over a rule learned from incomplete logs.

[Paper](paper/manuscript.pdf) · [Main experiment](docs/SHIFT-RESULTS.md) · [Python library](src/record_session.py) · [Reproduction guide](docs/VERIFICATION-V2.md)

![Certifying the winning order and bill took 1,764,124 answers and required at least 1,672,648. Using the order saved 202,612 answers and could have saved at most 270,832 on this rollout.](figures/cost.png)

*One answer means one question scored on one checkpoint. Ticks mark a lower bound on proof cost and the largest saving consistent with the incomplete test log.* [Chart code](figures/gen_fig_cost.py) · [Vector figure](figures/cost.pdf)

## Replay the decision

Run from the repository root with Python 3.10+. The check works offline with the standard library.

~~~sh
python -B -S verify_shift.py
~~~

The [verifier](verify_shift.py) starts from **86,646,456 correctness bits** across 6,372 checkpoints. Two lines from its output summarize the replay.

~~~text
208 smaller histories · 6164 offers · 30820 exact decisions · 3350 rejections
Trained vs Robust  gross +202,612   after acquisition -1,561,512 answers
~~~

All five orders agreed with exhaustive evaluation on **6,164 proposals**. They could report different first failures. The 208 runs reuse the same questions and 16 familiar training mixtures, limiting what they establish about transfer.

## How much could the missing answers change?

**Large** starts with the biggest task. **Robust** minimizes the worst possible bill over all ways to fill the gaps in Large’s log. **Trained** buys evidence to certify the cheapest order under a fixed tie rule and its exact training bill.

| Step | What the evidence establishes |
|---|---|
| Learn from the log | [Treat skipped checks as free](docs/CENSORED-RESULTS.md) and an estimated 9,596,422 answers become 12,647,433 in replay. |
| Pay for proof | The [search](docs/ACQUISITION-RESULTS.md) cost 5.47% more than the [proved lower bound](docs/INSERTION-PROOF.md) of **1,672,648**. A heuristic could pick the same winner for less. |
| Use the order | On the smaller models, Robust spent 51,474,690 answers and Trained spent 51,272,078. The training search left a net cost of **1,561,512** answers. |

**The incomplete log alone rules out repayment on this rollout.** Hide the answers Large skipped on the smaller models. If Robust and Trained reach the same hidden question, they have to see the same answer. Enforcing that constraint [bounds the saving](scripts/shared_log.py) between **−38,486 and +270,832**. Even in the most favorable case, certification costs at least 1,401,816 more answers than it saves. This follow-up fixes the orders, questions and proposal sequence.

The [primary test](docs/SHIFT.md) compared Robust with Large. The mean saving was **2.925%** with a 95% mixture bootstrap interval of **[1.896%, 4.163%]**. The lower endpoint missed the 2% requirement.

## Trace a single model update

On the Dolma 1.7 run without code, 4M parameters, seed 2, step 5,000, both policies found the same blocker.

| Policy | Path to rejection | Answers |
|---|---|---:|
| Large | OpenBookQA came last | 12,808 |
| Robust | BoolQ → CSQA → OpenBookQA | 4,724 |

This saving is unusually large. Open [shift.html](shift.html) locally after cloning to inspect every offer.

The [Record evaluator](src/record_session.py) checks batches of up to 64 questions. A rejection needs one decisive failure. An approval needs enough information to set the next thresholds before retiring the model. [Why those prefixes are necessary](docs/RECORD-PROOF.md)

Try the restart example in an isolated Python 3.12 environment.

~~~sh
python -m pip install "numpy==2.2.6" .
python examples/record_session.py
~~~

After scores of 100 and 97 out of 100, the [restored evaluator](examples/record_session.py) blocks a score of 94. Resetting to the last approval lets it through. [Integrate a scorer](docs/INTEGRATE.md)

## Where shortcuts fail

| Question | Finding |
|---|---|
| What if an audit accepts sampling risk? | Sharing question order [saved 14.01% of paid scores](docs/CHAIN-RESULTS.md) on average over fresh orders across 18 runs and missed a real regression. On BoolQ, a sampled gain of 19 became a full-task loss of 120. |
| Can feedback undermine a guarantee? | [Five bits about coverage](docs/STRATA.md) can break a run-wide error bound. [Exchanging group labels](docs/LEAST-PROOF.md) repairs a specific disclosure rule. |
| Do fewer questions mean faster inference? | In [nine local Pythia trials](docs/ARC.md) including weight loads, sharing was 1.85% slower than fresh orders at the median of three paired draws. DataDecide only measures answer counts. |
| Can valid files describe the wrong experiment? | [Two results were withdrawn](docs/IDENTITY.md) after eight pinned exports yielded only five distinct numerical states. |

## Verify the evidence

The first command checks the training purchases batch by batch. The second runs all 35 offline checks, including the longer seeded replays. Neither downloads weights or reruns GPU inference.

~~~sh
python -B -S scripts/batch_certificate.py
python -B -S verify_all.py --exact --jobs 4
~~~

[Study guide](docs/STUDIES.md) · [Prior work](docs/RELATED.md) · [Technical questions](docs/DEFENSE.md) · [Independent implementation challenge](review/README.md)

AI2 trained the DataDecide models and published the item-level responses. The [data inventory](docs/DATA.md) describes the [DataDecide](docs/TRAJECTORIES.md#data-and-model-provenance), [ARC](docs/ARC.md#sources-and-rights) and [MASSIVE](docs/DATA.md#public-panel-layout) records and the [Kensho WILD summaries](docs/DATA.md#transfer-and-sensitivity). No model checkpoints ship here.

Codex generated and ran the implementation and analysis at the owner’s request. Protocols have local records only. The owner exercise remains open. No external review or production deployment is claimed.
