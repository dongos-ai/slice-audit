# Slice Audit

**Should a model evaluator pay to find the cheapest way to test a release?** Start with incomplete logs from 35 archived runs. In a replay, our search bought **1,764,124 extra scores** to prove which order of eight checks was cheapest. The proved lower bound is 1,672,648. On 208 further runs at smaller sizes, the winning order saved **202,612** over one learned from an incomplete log. Even giving the selector the best order in hindsight for each entire run would have saved only 1,034,152.

[Paper, pp. 19–24](paper/manuscript.pdf#page=19) · [Trace one decision](shift.html#trace) · [Inspect the training proof](ordering.html#buy) · [Break a statistical guarantee](feedback.html) · [GPU measurements](scale.html) · [Reproduce](docs/VERIFICATION-V2.md)

A release team wants to block a model if **any** task slips more than three percentage points. It pays once per checkpoint and question. The reference could be the last approved model or the best approved result on each task. That choice matters. Among 332 updates accepted by an exhaustive comparison with the immediate incumbent, **44** were already below a previous peak by more than the allowance.

## An exact release rule

[Record](src/record_session.py) protects every earlier peak. Visit each model once, in batches of up to 64 questions per task. A rejection needs one decisive failure. On a promotion, stop as soon as every possible completion implies the same next thresholds. This is [the shortest necessary prefix on each task](docs/RECORD-PROOF.md) given fixed orders, a first-failure report and the requirement to be ready for another release.

Open [the smaller-model replay](shift.html) and select Dolma 1.7 without code, 4M, seed 2, step 5,000. Large tests the biggest task first. It buys 12,808 answers before failing on OpenBookQA. Robust buys 4,724, reaching the same failure after BoolQ and CSQA. The saving is unusually large. The exhibit includes every other offer.

![Average saving of Robust over Large on seven smaller model sizes. Of 208 histories, 108 were cheaper, 97 tied and three cost more. The 95% mixture interval misses the target.](results/shift.svg)

**All 30,820 decisions matched the full census** on 6,372 checkpoints across 16 familiar AI2 mixtures. Robust saved **2.925%** [1.896%, 4.163%] over Large. The lower endpoint needed to exceed 2%. This [size-transfer test](docs/SHIFT-RESULTS.md) missed, as did the [earlier transfer comparison](docs/ORDERING-RESULTS.md) on 18 larger runs. First failures can differ even with perfect agreement on promotion.

### Why proving an optimum costs more

- **Trust only what was observed.** On 35 larger-model training histories, the Large log stops at the first failure. [Treat omitted checks as free](ordering.html#logs) and a projected bill of 9,596,422 becomes 12,647,433. [One completion](docs/CENSORED-PROOF.md) simultaneously maximizes the bill for every order. Robust uses that fact to guarantee a saving of at least 418,021 on those histories.
- **Find the winner without pricing every order.** Identifying all 40,320 bills would cost 3,296,406 extra scores. [Search for just the first minimum and its exact cost](docs/ACQUISITION-RESULTS.md). The additional 1,764,124 purchases were 5.47% above a proved lower bound. Most of the gain over a sweep came from reconsidering after each task. At fixed priority, switching to batches saved just 960 more.
- **Test the price on smaller models.** Even hiding all answers skipped by Large in that new panel, the [joint bounds](scripts/shared_log.py) prove the trained order could save at most **270,832** over Robust. The training proof cannot pay for itself here. A heuristic that happens to select the same order could be much cheaper.

![The price of proving the winning order instead of every order, with lower bounds and whole-sweep comparisons on four histories.](results/batches/figure.svg)

### Reproduce an exact bill

From this directory, Python 3.10+ needs no packages or network to check the archived evidence. The first command covers every smaller-model decision. The second verifies the training purchases. The third checks all studies, including sampled decisions and cache reuse, and takes longer.

~~~sh
python -B -S verify_shift.py
python -B -S scripts/batch_certificate.py
python -B -S verify_all.py --exact
~~~

An [independent restart replay](docs/ORDERING-RESULTS.md#can-the-next-checkpoint-start-from-a-saved-state) restored 2,168 decision snapshots, with a maximum serialized size of 823 bytes. [Try the peak rule](peaks.html), [change the order](ordering.html) or [use your own scoring function](docs/INTEGRATE.md).

## When a team accepts a small chance of error

On [542 real training checkpoints](docs/CHAIN-RESULTS.md), sharing the question order within each task saved **14.01% of paid scores** on average across 18 runs (95% descriptive interval 13.52%–14.54%). Both policies kept every cache hit. The challenger became the next reference even after a rejection. Without caching, sharing requested 0.19% **more** scores. It also missed one real regression.

![One checkpoint serving two neighbors. For this example, fresh orders paid for 10,087 answers and sharing paid for 8,640.](results/chains/figure.svg)

In [the miss](chains.html), 192 sampled BoolQ questions suggested a gain of 19 correct answers. The full 3,270 showed a loss of 120 against 98 allowed. In [a separate incumbent study](docs/DECISION-RESULTS.md#an-error-can-disappear-while-its-cost-persists), a fresh-order mistake changed the next comparison. The paths later rejoined with different caches.

### What can the model designer see?

Start a run with a fixed set of labeled tasks. Block a challenger if it loses more than three percentage points on **any** task. The audit tries to reach the same verdict as scoring every question. The chance of any wrong verdict over a prespecified run is at most 2.5% under the [sampling and feedback assumptions](docs/FEEDBACK.md).

- **Pass or block only.** An incumbent can stay in place through many rejections. Before the first wrong decision, the controller follows the path a perfect census would have taken. That single path suffices for the error bound.
- **One coverage report.** Merely learning which of 32 groups was sampled least can break the bound. A [constructed five-bit example](docs/STRATA.md) proves at least a 2.7248% chance of false clearance. [Replay draw 34](feedback.html) to find a wrong answer the audit actually saw.
- **One group name, with a repair.** [Exchange two labels](least.html) before the next comparison. For a common model with two planned batches of 256 questions from 32 groups of 64, this buys just 4.95 new answers on average. The [proof](docs/LEAST-PROOF.md) shows this is the lowest possible cost at these fixed depths among methods keeping the next order uniform given earlier minimum-group reports. With early stopping, [exchange saved 0.54% over renewing all group labels](docs/LEAST-RESULTS.md).
- **A returning reference.** [Change which order is saved](least.html#repeat). For 128 fixed samples in the same example, exchanging from the incumbent’s first plan costs 266.78 distinct answers in expectation. Using the immediately preceding plan costs 347.79. The [optimality proof](docs/ANCHOR-PROOF.md) requires a common minimum count. [Letting that minimum change](docs/ANCHOR-MENU.md) brings the achievable cost below 266.38. On [actual stopping paths](docs/ANCHOR-RESULTS.md) the mean saving was 0.028%, with an interval spanning zero. Pooling counts instead cost 17,256 extra answers.
- **Planned coverage.** [Shuffle the positions of the groups](coverage.html) after each offer. Keep a private order inside every group. This permits a coverage report for a fixed planned window, even on a task that stopped sooner.
- **A complete diagnostic.** [Release the transcript between groups](docs/RESTART-PROOF.md) and draw a new, independent order for the next group. Keep the incumbent’s existing answers. Each new comparison starts its own evidence calculation, with the same overall budget.

A new panel of **518 checkpoints** retained the reference whenever a challenger failed. Verdict-only sharing saved **11.73%** [10.24%, 13.06%]. A conservative correction for one potential eleven-bit message cost **7.56% more** than fresh orders. A complete disclosure after the first offer with a fresh draw for the remaining offers saved **11.02%**. Releasing a new 32-group coverage plan every time saved **11.31%**. Each direction held in all 18 runs. The archive prices permission to disclose. The constructed example actually uses the report to pick a model. [See the comparison](docs/DECISION-RESULTS.md) and [the restart experiment](docs/RESTART-RESULTS.md).

## Do fewer scores mean faster inference?

On one RTX 5070 Ti, the answer changed with the workload. AI2 trained the DataDecide checkpoints and supplied the [item-level responses](docs/TRAJECTORIES.md#data-and-model-provenance). Those replays can measure purchases. The measurements below use separate local Pythia inference on ARC.

| Workload | Median paired time change | What could go wrong? |
|---|---:|---|
| [Resident model](arc.html) · 12 trials | Routing saved 51.47% vs anytime uniform | The model started loaded. This was one update. |
| [Six-step chain](docs/ARC.md) · 9 trials | Shared orders took 1.85% longer vs fresh | In one draw 380 fewer questions did not cover four additional model loads. |
| [Five smaller candidates](scale.html) · 45 trials | Routing saved 13.92% vs uniform | Only three timed draws. Twelve of 15 pairs asked for identical batches. Every candidate failed. |

On the [replacement screen](docs/SCALE-RESULTS.md) all 73,804 timed predictions agreed with the census record. Routing saved 4.90% of questions over 32 screens using stored responses. Excluding the 1.4B candidate reversed the result to **6.46% more**. A separate [scored-reference replay](trajectory.html) saved 6.33% on 543 checkpoints, falling to 0.61% when each intermediate reference had to be complete.

## A checksum can pass while the experiment is wrong

The initial 100k and 120k Pythia runs returned identical predictions and margins. Both were withdrawn. Across eight pinned revisions, the monolithic exports contained **five numerical states**. Three exports differed from the final model by the sign of one zero across 2,775,208,960 learned values. The corrected panel uses eight numerically distinct original states from the same commits.

[Inspect all 388 tensor comparisons](identity.html) · [Read the retraction and check 50 KiB of publisher data](docs/IDENTITY.md) · [Inspect the source lock](docs/weights.json)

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

- [Callback contracts](docs/INTEGRATE.md) cover aligned correctness arrays, candidate-error mappings, timeouts and unresolved outcomes. The scorer and the controller must be isolated for shared audits. The local Python callbacks cannot enforce that separation.
- [Private replay](docs/INTEGRATE.md#a-receipt-for-a-private-minimum-group-run) stores the unasked part of the plan and reconstructs actual charges. Keep this optional record with the trusted auditor.
- [Study verification](docs/VERIFICATION-V2.md) distinguishes a no-install audit, full seeded replays, source reconstruction and live inference. [Original multilingual study](FIRST-STUDY.md) and [MASSIVE explorer](index.html) retain earlier evidence.
- [How this relates to earlier work](docs/RELATED.md) · [Technical walkthrough](docs/DEFENSE.md) · [Independent owner exercise](review/README.md) · [Chain ledger checks](docs/CHAIN-CHECKS.md) · [Pilot proof](docs/PROFILE.md)

Codex generated and ran the implementation and analysis at the owner’s request. The protocols have local records only. The [owner exercise](review/owner.py) remains for the applicant. No external peer review, adoption or production deployment is claimed. Attribution details accompany the [DataDecide](docs/TRAJECTORIES.md#data-and-model-provenance), [ARC](docs/ARC.md#sources-and-rights) and [multilingual](docs/DATA.md) studies.
