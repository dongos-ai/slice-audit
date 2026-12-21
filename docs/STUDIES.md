# Further studies in model evaluation

[Main experiment](../README.md) · [Paper](../paper/manuscript.pdf) · [Verification guide](VERIFICATION-V2.md) · [Related work](RELATED.md)

Three questions lead to different experiments. A test order changes the price of an exact verdict. A sample can change the verdict itself. A GPU can spend more time loading a model than scoring the extra questions. Start with the evidence closest to the decision you need to make.

| Decision | First read | Implementation | Inspect locally |
|---|---|---|---|
| Protect a task against cumulative drift | [Task peaks](PEAK-RESULTS.md) | [Single-visit evaluator](../src/record_session.py) | [Which model regressed?](../peaks.html) |
| Learn from partial evaluations | [Missing task costs](CENSORED-RESULTS.md) | [Minimax rule](../src/censored_order.py) | [Swap the logger](../ordering.html#logs) |
| Prove the first cheapest order and bill | [Evidence purchases](ACQUISITION-RESULTS.md) | [Batch checker](../scripts/batch_certificate.py) | [Price the proof](../ordering.html#buy) |
| Evaluate that choice on smaller models | [All 208 histories](SHIFT-RESULTS.md) | [Independent check](../verify_shift.py) | [Test a different order](../shift.html#trace) |
| Disclose information between offers | [Five-bit counterexample](STRATA.md) | [Exchange bound](../scripts/least_bound.py) | [Change the report](../feedback.html) |

The interactive pages run locally from a checkout. Each experiment records its own evidence and limitations. In particular, the sampled experiments below use different policies from the exact order comparison.

## Does the search pay for itself?

On the original 35 histories, Large ran the largest task first and stopped at the first failure. Missing outcomes tell us little about how a reordered test would fare. [A single possible completion](CENSORED-PROOF.md) gives the most expensive bill for every fixed order at once. Minimizing that worst-case bill yields Robust, which guarantees a saving of at least 418,021 answers over Large on these histories.

Pricing every one of the 40,320 orders exactly would require 3,296,406 extra answers. [Certifying only the first cheapest order and its bill](ACQUISITION-PROOF.md) took 1,764,124 in the implemented search. The [lower bound](INSERTION-PROOF.md) leaves the optimal acquisition cost open.

![Observed costs of proving the cheapest order under several log and purchase rules](../results/batches/figure.svg)

On the [smaller models](SHIFT-RESULTS.md), the order learned from this search saved 202,612 over Robust. With hindsight, even the best single order for each of the 208 runs could only save 1,034,152. A selector allowed to change orders for every proposal could in principle save 1,964,218. The latter sees outcomes before choosing. Its savings bound what a real evaluator could achieve under the same rules.

To reproduce the README figure, use `python -B -S figures/gen_fig_cost.py` for the quantities and `python figures/gen_fig_cost.py --render` for the PNG and vector PDF. The optional rendering step used Python 3.12, Matplotlib 3.10.3 and NumPy 2.2.6. The script reads [shift.json](../results/shift.json). The [independent verifier](../verify_shift.py) separately recalculates the numbers from the archived answers.

## How much did Robust save over Large?

This comparison prices two policies that require no purchases beyond the original training log. The result changed with the model size. A run can have identical promotion decisions while reporting a different first failure.

![Robust compared with the large-first order on seven model sizes. It cost less on 108 runs, the same on 97 and more on three.](../results/shift.svg)

The [restart replay](ORDERING-RESULTS.md#can-the-next-checkpoint-start-from-a-saved-state) restored 2,168 decision snapshots, with a maximum serialized size of 823 bytes. [Try a restart](../examples/record_session.py) or [supply a scorer](INTEGRATE.md).

## When a team accepts a small chance of error

On [542 real training checkpoints](CHAIN-RESULTS.md), sharing the question order within each task saved **14.01% of paid scores** on average across 18 runs (95% descriptive interval 13.52%–14.54%). Both policies kept every cache hit. The challenger became the next reference even after a rejection. Without caching, sharing requested 0.19% **more** scores. It also missed one real regression.

![One checkpoint serving two neighbors. For this example, fresh orders paid for 10,087 answers and sharing paid for 8,640.](../results/chains/figure.svg)

In [the miss](../chains.html), 192 sampled BoolQ questions suggested a gain of 19 correct answers. The full 3,270 showed a loss of 120 against 98 allowed. In [a separate incumbent study](DECISION-RESULTS.md#an-error-can-disappear-while-its-cost-persists), a fresh-order mistake changed the next comparison. The paths later rejoined with different caches.

### What can the model designer see?

Start a run with a fixed set of labeled tasks. Block a challenger if it loses more than three percentage points on **any** task. The audit tries to reach the same verdict as scoring every question. The chance of any wrong verdict over a prespecified run is at most 2.5% under the [sampling and feedback assumptions](FEEDBACK.md).

- **Pass or block only.** An incumbent can stay in place through many rejections. Before the first wrong decision, the controller follows the path a perfect census would have taken. That single path suffices for the error bound.
- **One coverage report.** Merely learning which of 32 groups was sampled least can break the bound. A [constructed five-bit example](STRATA.md) proves at least a 2.7248% chance of false clearance. [Replay draw 34](../feedback.html) to find a wrong answer the audit actually saw.
- **One group name, with a repair.** [Exchange two labels](../least.html) before the next comparison. For a common model with two planned batches of 256 questions from 32 groups of 64, this buys just 4.95 new answers on average. The [proof](LEAST-PROOF.md) shows this is the lowest possible cost at these fixed depths among methods keeping the next order uniform given earlier minimum-group reports. With early stopping, [exchange saved 0.54% over renewing all group labels](LEAST-RESULTS.md).
- **A returning reference.** [Change which order is saved](../least.html#repeat). For 128 fixed samples in the same example, exchanging from the incumbent’s first plan costs 266.78 distinct answers in expectation. Using the immediately preceding plan costs 347.79. The [optimality proof](ANCHOR-PROOF.md) requires a common minimum count. [Letting that minimum change](ANCHOR-MENU.md) brings the achievable cost below 266.38. On [actual stopping paths](ANCHOR-RESULTS.md) the mean saving was 0.028%, with an interval spanning zero. Pooling counts instead cost 17,256 extra answers.
- **Planned coverage.** [Shuffle the positions of the groups](../coverage.html) after each offer. Keep a private order inside every group. This permits a coverage report for a fixed planned window, even on a task that stopped sooner.
- **A complete diagnostic.** [Release the transcript between groups](RESTART-PROOF.md) and draw a new, independent order for the next group. Keep the incumbent’s existing answers. Each new comparison starts its own evidence calculation, with the same overall budget.

A new panel of **518 checkpoints** retained the reference whenever a challenger failed. Verdict-only sharing saved **11.73%** [10.24%, 13.06%]. A conservative correction for one potential eleven-bit message cost **7.56% more** than fresh orders. A complete disclosure after the first offer with a fresh draw for the remaining offers saved **11.02%**. Releasing a new 32-group coverage plan every time saved **11.31%**. Each direction held in all 18 runs. The archive prices permission to disclose. The constructed example actually uses the report to pick a model. [See the comparison](DECISION-RESULTS.md) and [the restart experiment](RESTART-RESULTS.md).

## Do fewer scores mean faster inference?

On one RTX 5070 Ti, the answer changed with the workload. AI2 trained the DataDecide checkpoints and supplied the [item-level responses](TRAJECTORIES.md#data-and-model-provenance). Those replays can measure purchases. The measurements below use separate local Pythia inference on ARC.

| Workload | Median paired time change | What could go wrong? |
|---|---:|---|
| [Resident model](../arc.html) · 12 trials | Routing saved 51.47% vs anytime uniform | The model started loaded. This was one update. |
| [Six-step chain](ARC.md) · 9 trials | Shared orders took 1.85% longer vs fresh | In one draw 380 fewer questions did not cover four additional model loads. |
| [Five smaller candidates](../scale.html) · 45 trials | Routing saved 13.92% vs uniform | Only three timed draws. Twelve of 15 pairs asked for identical batches. Every candidate failed. |

On the [replacement screen](SCALE-RESULTS.md) all 73,804 timed predictions agreed with the census record. Routing saved 4.90% of questions over 32 screens using stored responses. Excluding the 1.4B candidate reversed the result to **6.46% more**. A separate [scored-reference replay](../trajectory.html) saved 6.33% on 543 checkpoints, falling to 0.61% when each intermediate reference had to be complete.

## A checksum can pass while the experiment is wrong

The initial 100k and 120k Pythia runs returned identical predictions and margins. Both were withdrawn. Across eight pinned revisions, the monolithic exports contained **five numerical states**. Three exports differed from the final model by the sign of one zero across 2,775,208,960 learned values. The corrected panel uses eight numerically distinct original states from the same commits.

[Inspect all 388 tensor comparisons](../identity.html) · [Read the retraction and check 50 KiB of publisher data](IDENTITY.md) · [Inspect the source lock](weights.json)

## Run the library

Use Python 3.12 in an isolated environment. The wheel exposes the `sliceaudit` package. Run examples from the source checkout to access the included correctness arrays.

~~~sh
python -m pip install "numpy==2.2.6" .
python -m unittest discover -s tests -v
python examples/release.py
python examples/chain.py
python examples/incumbent.py
python examples/coverage.py
python examples/least.py
python examples/receipt.py
python examples/peaks.py
python examples/record_session.py
python examples/task_order.py
python examples/censored_order.py
python examples/learn_order.py
~~~

- [Callback contracts](INTEGRATE.md) cover aligned correctness arrays, candidate-error mappings, timeouts and unresolved outcomes. The scorer and the controller must be isolated for shared audits. The local Python callbacks cannot enforce that separation.
- [Private replay](INTEGRATE.md#a-receipt-for-a-private-minimum-group-run) stores the unasked part of the plan and reconstructs actual charges. Keep this optional record with the trusted auditor.
- [Study verification](VERIFICATION-V2.md) distinguishes a no-install audit, full seeded replays, source reconstruction and live inference. [Original multilingual study](../FIRST-STUDY.md) and [MASSIVE explorer](../index.html) retain earlier evidence.
- [How this relates to earlier work](RELATED.md) · [Technical walkthrough](DEFENSE.md) · [Independent owner exercise](../review/README.md) · [Chain ledger checks](CHAIN-CHECKS.md) · [Pilot proof](PROFILE.md)
