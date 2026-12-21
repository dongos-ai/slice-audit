# Defend the cache result

[Paper](../paper/manuscript.pdf) · [Replay an audit](../chains.html) · [Check a weight tensor](../identity.html) · [Independent exercise](../review/README.md)

For the deterministic studies, [check a peak decision](#can-the-auditor-survive-a-slow-decline), [reorder an incomplete log](#can-you-learn-from-the-checks-you-skipped) or [price the evidence for a winner](#can-you-stop-before-you-know-the-task-verdict).

## A two-minute demonstration

**0–25 seconds.** Start with three fixed checkpoints A, B, C. In the comparison A → B, B is the challenger. In B → C, B is the reference. The team needs a pass or block for each comparison. If a task loses more than three percentage points of net accuracy, block. A team requiring every item score should run the full census.

**25–55 seconds.** Give each task one random order. If B needs the first 384 answers and later the first 640, buy just 256 more. Compare to fresh random orders with the same cache. In [18 fixed training trajectories](CHAIN-RESULTS.md), sharing saved **14.01%** of paid scores, weighting each run equally. Pooled requests before cache hits actually rose 0.19%. More reuse paid for the difference.

**55–90 seconds.** Select “Wrong decision” in the [replay](../chains.html). The first 192 BoolQ questions suggested a net gain of 19 correct answers. The full task showed a loss of 120 and allowed only 98. This was the sole wrong verdict across 576 shared-order replays. That observation alone cannot certify the error bound.

**90–120 seconds.** Switch to [the weight check](../identity.html). Identical margins triggered an audit of 388 parameter tensors. Despite matching file checksums, three exports numerically duplicated the final model. Two runs were withdrawn. The [corrected timing with a scored reference](ARC.md#live-timing-with-an-already-scored-reference) excludes initial loading. The [one-model protocol](ARC-CHAIN.md) charges every load and unused prefetch. Score counts alone cannot establish a wall-clock gain.

## Five questions an interviewer should ask

1. **Why can you share randomness at all?** Each fixed pair gets a marginally uniform order per task. For a controller seeing only verdicts, fix its independent randomness and imagine feeding it census decisions. Its first error must occur on [that fixed path](FEEDBACK.md). Take a union bound there. Conditioning on earlier verdicts within the same order could bias the remaining comparisons. Public replay seeds are for frozen models. Adaptive selection requires hidden orders and fixed answers per model and item.
2. **Where does 2.5% come from?** With E planned comparisons, set d = 40E. A false clearance requires clearing one fixed failing task, at risk at most 1/d. On a passing pair, any of G tasks can falsely block, at risk at most 1/(dG) each. Only one direction is possible on each fixed pair. Hence the chance of any error in one run is at most E/d = 1/40. The fraction of approvals that are wrong can be higher. Derive the [one-draw expectation](DIFFERENCE.md#why-stopping-and-reuse-preserve-the-bound) and explain why rounding wealth down is conservative.
3. **Did lucky pairings create the win?** In every fixed run, even the most expensive shared draw cost less than the cheapest fresh draw. The [narrowest gap was 4.36%](CHAIN-RESULTS.md#does-the-pairing-of-random-draws-matter). Trying all 32 × 32 pairings reuses the same draws. The interval resamples 18 runs. A single interior checkpoint can still cost more. Verify [the totals and the empirical lower bound](CHAIN-CHECKS.md).
4. **Why exclude a task’s own pilot from the branch decision?** In the [scored-reference experiment](PROFILE.md), the first batch serves as evidence for that task. Conditioning on all other pilots fixes its branch without selecting a favorable first draw. For an elementary counterexample, imagine one error among 40 uniformly shuffled items. Blocking if the first item is wrong has probability 1/40. Choosing between the first and second positions after looking doubles it. The [two-look example](../review/challenge.py) demonstrates overlap in the other direction.
5. **What happens to a partial or late reply?** [AuditPlan](../src/session.py) charges submitted work, checks exact item identities, requires Boolean values and reports unresolved when a deadline or work limit is crossed. Transport timeouts belong to the caller. A transcript proves internal consistency only. Replaying a transcript cannot authenticate the model that produced it. Explain why the [GPU check](ARC-CHAIN.md) compares every submitted prediction, even one bought speculatively and never used.

## When the release policy changes

**What if a rejected model never ships?** In [18 additional runs](DECISION-RESULTS.md), the incumbent changed only on acceptance. Shared orders saved **11.73%** against fresh orders with caching. Forcing both policies to follow the census incumbents moved the estimate by 0.0012 percentage points. Their caches could still differ. The two panels have different models, so subtracting 11.73% from 14.01% cannot isolate the effect of the release policy.

**How much can a coverage report reveal?** In the [five-bit example](../feedback.html), after the first verdict report only the index of the least sampled of 32 groups. Choose a challenger missing the first 62 of that group’s 64 items. Every choice fails the census. Reusing the order at the original threshold gives a false pass probability of [at least 2.7248%](STRATA.md), including paths with one observed loss. Multiplying the second denominator by 32 suffices for this report. The separate **eleven-bit** reservation multiplied later denominators by 2,048 and cost 7.56% more than fresh orders. No message was sent in that cost study.

**What if an engineer needs the entire trace?** [Set disclosure boundaries in advance](RESTART-PROOF.md). Keep IDs, timing, costs and scorer state private within each group. At a boundary disclose the past, then draw fresh independent orders. Reuse an answer only when the new order requests that exact model and item. Reset evidence at each comparison and keep d = 40E across **all** groups. Count aborts against the budget without granting approval or rerolling.

**How do you publish one useful diagnostic without a new order?** Choose one least represented group uniformly among ties in a predetermined prefix. Exchange its label with a fresh uniformly drawn label across the **whole** plan. Keep each group's private list and carry the new label as the mark. The [marked distribution](LEAST-PROOF.md) is invariant under relabeling. Revealing the minimum count as well would break the argument because that count persists. For 32 groups of 64, two planned prefixes of 256 require 4.949 new purchases on average for their common model. The [0.5425% saving against full label refresh](LEAST-RESULTS.md) measures the smaller payoff with adaptive stopping and an actual cache.

**What would you disclose if the engineer needs item IDs?** The one-name theorem does not cover that request. With [a complete report after offer one](RESTART-RESULTS.md) and secret new orders thereafter, the archive saved 11.02% against per-offer randomization. If the engineer asks for a transcript after every decision the policy reduces to Fresh.

**Can a perfect audit still ship a large regression?** Of [332 census approvals](DECISION-RESULTS.md#what-if-the-benchmark-itself-moves), 13 lost more than three points on some task against the initial model and 44 against that task’s best previous accepted score, including the initial model. One update lost 2.05 points on BoolQ locally and **7.68 points** from its earlier high. These counts describe the observed path. Enforcing a permanent floor could change later incumbents.

**Why isn't the best pairwise plan enough?** Try the [four offers](../least.html#repeat) with marks A, B, C, A. Swapping two counts of one moves a mark without changing the prefix counts. On the next swap that difference in state costs one extra item. For a fixed model and horizon, [saving the first plan](ANCHOR-PROOF.md) minimizes expected total unique items if the minimum stays fixed and every next marked order has the required law given earlier reports. The [menu](ANCHOR-MENU.md) shows why the restriction matters even for 32 groups.

**Could an auditor reconstruct the run from just the scorer log?** A task that stops at 64 can still disclose a minimum based on 256 positions. The other 192 affect the choice of the next model. A [private receipt](INTEGRATE.md#a-receipt-for-a-private-minimum-group-run) captures the initial permutations, all marks, purchases and decisions. Replaying it checks consistency. An alternative internally consistent record can still pass. Publishing its unused orders would invalidate the information boundary.

## Do fewer answers mean a faster GPU run?

**Try a break-even calculation.** In the [six-checkpoint replay](../arc.html), on draw 1 the fresh strategy paid for 10,748 questions and 14 model loads. The shared strategy paid for 10,368 and 18. In a simplified accounting model, one extra load has to cost fewer than 95 average questions for sharing to win on this draw. Across 32 paired schedules both policies paid for exactly 452 loads, so any common price cancels out of the *pooled difference*. This cancellation gives no guarantee for a single trial. Use the recorded times for a wall-clock comparison.

**What would invalidate that comparison?** Uncharged prefetch, moving tokenization outside one arm, using different model revisions, or giving cache credit before a model answered. Each [recorded trial](../results/arc-chain/runs/) archives the order of model loads, submitted requests and predictions. An [interrupted rotation](ARC-RESTART.md) was preserved outside the timing result. Explain why a successful hash check still left a separate [checkpoint identity problem](IDENTITY.md).

## Can the auditor survive a slow decline?

**Test the rule.** In [Falcon with CC, 750M seed 2](../peaks.html), inspect step 48,750 on BoolQ. The challenger got 1,890 right, the incumbent 1,952 and the earlier accepted peak 2,033. The allowance is 98. A loss of 62 passes locally. A loss of 143 from the peak fails. In the [17 additional runs](PEAK-RESULTS.md) the peak rule blocked 45 of 354 local approvals. Each rule followed its own promotions on the same 498 offers.

**Where could another scorer save work?** Run `python -B -S verify_order.py --exact` and inspect `additional main`. Lazy bought 6,152,777 answers. A [hindsight proof](ORDER-RESULTS.md) of the verdicts alone can use 4,298,786. Require the same first failing task, fixed item prefixes and whole batches, and that minimum rises to 6,111,978. Even a perfect purchase strategy could save at most **40,799 answers (0.663%)** under those restrictions. Reversing task priority saved Lazy 799,069. Explain why that changes the contract.

**Why retire a model early?** [Lazy](PEAK-ONLINE.md) saved 0.5188% over Commit on average across these runs, missing the 2% target. [Record](RECORD-PROOF.md) can close a visit as soon as the next passing threshold is certain, even with an unknown score. Against Record, Lazy saved 19,153 answers in total but switched models 9,795 more times. At two answer units per switch it loses by **437**. A [second weight slot](RESIDENCY-RESULTS.md) can avoid reloads. Which part of that hypothetical charge would still apply?

## Can you learn from the checks you skipped?

Open [the incomplete logs](../ordering.html#logs). Select **Large first** and **35 training runs**. The original bill was 10,360,080 answers. Try three rules on those same offers. All three preserve every approval and rejection.

1. **Assume skipped tasks are free.** The chosen order appears to cost 9,596,422. The full archive shows 12,647,433. Why did a predicted saving turn into **2,287,353 extra answers**? A task skipped after a failure can cost work if moved ahead of it.
2. **Minimize the worst bill.** Explain why making every skipped task with a positive threshold pass on its last question maximizes the bill for *every order at once*. Even that completion saves **418,021 answers**. A different completion can change 24 first failures. In the archive 15 changed.
3. **Also keep the first failure.** The endpoints coincide. Explain why the bill becomes exact when every skipped task with a positive threshold stays behind its logged failure. Only five of 40,320 orders qualify. The best saves **116,462 answers**.

Check the [proof](CENSORED-PROOF.md) and run `python -B -S verify_censored.py --json`. These are [retrospective guarantees](CENSORED-RESULTS.md) on fixed proposals. What breaks if the next model is trained in response to a different reported failure?

## Can you stop before you know the task verdict?

Run [the two examples](../examples/learn_order.py) with `python examples/learn_order.py`. In the second, B already failed at 64 answers. A requires 2,037 hits out of 2,100. An all-miss first batch would let A fail at 64 too, and A wins a tie by index. **One hit** rules out that tie. The rest of A can no longer change which order wins. Why must the auditor still pay for all 64 answers in the batch?

On the constructed all-hit sequence, waiting for A to pass buys 2,048 answers. [Reranking after each batch](BATCHES.md) buys 64. Both certify B first and a historical bill of 2,228 including initialization. One batch is necessary here because zero purchases leave the tie possible.

**What must the search prove?** Open [Buy evidence](../ordering.html#buy) on the large-first training log. For any skipped positive-threshold task, put it first and the logged failure second. While the first is undecided, two completions can force it to pass or fail on the last item. Only the pass pays for the second task. This explains why [pricing all 40,320 orders](ACQUISITION-PROOF.md) requires 3,296,406 extra answers. Certifying just the lexicographically first minimum **and its bill** took 1,764,124. The [necessary lower bound](INSERTION-PROOF.md) is 1,672,648. The remaining 91,476 is an upper limit on possible savings.

**Which change helped?** Compare the [controls](ACQUISITION-RESULTS.md#which-change-helped). Rechecking after each completed task with the same priority cost only 960 more answers than rechecking after each batch. The large saving over a full sweep cannot all be credited to partial tasks. On transfer the [frozen winner](ORDERING-RESULTS.md) saved 17,216 more than the large-log minimax order, far short of its training evidence cost. Refitting on transfer answers a different question.

## When could learning a better order pay for itself?

In the [smaller-model study](SHIFT-RESULTS.md), a training proof costing 1,764,124 answers bought a 202,612-answer gross reduction over Robust on one rollout. Even the best fixed order given every test result saves only 219,168. Two questions challenge that interpretation.

1. **What if we never acquired the scores hidden behind Large's first failure?** [Enumerate compatible pairs of first failures](../scripts/shared_log.py). Jointly visited tasks cancel. The true gross saving for Trained is between −38,486 and +270,832 on every completion. One cannot even infer the sign, yet the interval rules out repayment.
2. **Why insist on one order?** A selector given foresight can save 1,034,152 if it chooses separately for every run. Allow it to change for every offer and the ceiling grows to 1,964,218. A feasible online order would still have to earn the improvement with information available before the decision.

Open [the model-size comparison](../shift.html#price) and change the fee. The lower bound applies to certifying both the original training winner and its exact cost. Selecting an order without a proof is a different obligation.

## Evidence and ownership

An accurate short description is “An AI-assisted checkpoint audit reused answers across adjacent model comparisons. It reduced paid evaluations by 14.01% on average across 18 archived runs and exposed a false clearance. A separate Pythia experiment timed candidate scoring against an already scored reference.” State that AI2 trained the archived models and EleutherAI trained Pythia. Only report timing for the workload actually measured.

Before using a personal action verb, reproduce the missed BoolQ decision by hand and solve the [jointly calibrated gate](../review/README.md) independently. Keep a short derivation, a counterexample to a shortcut and your validation records. The exercise and judge were generated with Codex. Replaying public model outputs does not show that any organization deployed this service.
