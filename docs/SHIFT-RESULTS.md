# Does the proof of the cheapest order pay for itself?

[Inspect every offer](../shift.html) · [Design](SHIFT.md) · [Inventory](size-shift.json) · [Run data](../results/shift.json) · [Replay](../verify_shift.py)

**No, on this workload.** Proving which task order cost least on 35 training histories used 1,764,124 additional answers. Applying it to 208 smaller-model histories saved 202,612 answers over the rule available for free from the incomplete training log. The net was **1,561,512 extra answers**. The gap survives even if the training proof costs only its known lower bound and the buyer gets the best single test order in hindsight.

The rule available without proof, Robust, saved **2.925%** compared with Large. The 95% mixture bootstrap interval was **1.896% to 4.163%**. The target required the lower endpoint to exceed **2%**. This comparison missed. The earlier [750M and 1B comparison](ORDERING-RESULTS.md) also missed its target, with a different primary rule.

## What one answer buys

Score one question on one checkpoint. On each task, the new accuracy must fall no more than three percentage points below the best approved accuracy. [Record](RECORD-PROOF.md) uses each checkpoint once. It reads each task in archived item order, in batches of up to 64. On a rejection it stops at the first proved failure. On a promotion it also settles the thresholds for the next release. Include the first checkpoint and prepare for another proposal even after the last promotion.

Large starts with the largest task. Small uses the reverse. On the training histories observe only what Large bought. [Robust](CENSORED-RESULTS.md) minimizes the highest training bill consistent with that incomplete log. Preserve adds a constraint that no training completion can change the first reported failure. Trained is the lexicographically first cheapest order on the actual training data. Its [proof cost](ACQUISITION-RESULTS.md) covers both identity and exact bill. A heuristic need not pay this price. In fact Robust coincides with the full-data failure-rate order here.

### One surprising run

Select `dolma1.7-no-code`, 4M, seed 2 in [the exhibit](../shift.html#panel). At step 5,000 Large spends 12,808 answers to reach OpenBookQA last. Robust buys 3,136 BoolQ, 1,088 CSQA and 500 OpenBookQA answers, then stops. Both identify the same failure. All four rejections on this short run share the same blocker. Their charges differ. The saving is 8,084 at this step and 32,232 over the run (46,092 instead of 78,324, down 41.15%). Small does better still at 29,196. This is the largest relative Robust saving, chosen for illustration after scoring.

## What happens across the panel?

All five orders agreed with the full census on every one of **6,164 offers**. Each recorded 2,814 promotions, 3,350 rejections and 6,164 model switches. A changed diagnostic is a different first failure on a rejection. Every subsequent proposal stays fixed regardless of feedback.

| Order | Total answers | Fewer / tied / more runs vs Large | Mean saved vs Large | Changed diagnostics |
|---|---:|---:|---:|---:|
| Large | 53,190,556 | 0 / 208 / 0 | 0 | 0 |
| Small | 77,184,692 | 19 / 12 / 177 | −60.575% | 282 |
| Robust | 51,474,690 | 108 / 97 / 3 | +2.925% | 24 |
| Preserve | 52,662,073 | 107 / 101 / 0 | +0.933% | 1 |
| Trained | 51,272,078 | 108 / 97 / 3 | +3.332% | 24 |

First take one minus the ratio of the two bills within each run. Average runs equally within each mixture and average the 16 mixtures equally. Dividing totals instead gives **3.226%** saved for Robust. The interval above uses 10,000 paired whole-mixture resamples under the [fixed design](SHIFT.md). It measures sensitivity to these mixtures. All training sources are from related families and the questions recur.

![Mean answer savings by size, wins, ties and losses. The whole-mixture interval crosses the required 2% threshold.](../results/shift.svg)

| Prior role of mixture | Mixtures | Runs | Cheaper / tied / dearer | Mean Robust saving |
|---|---:|---:|---:|---:|
| Order fitting | 6 | 78 | 42 / 33 / 3 | 3.019% |
| Earlier transfer | 3 | 39 | 20 / 19 / 0 | 1.515% |
| Other earlier studies | 7 | 91 | 46 / 45 / 0 | 3.449% |
| All except fitting | 10 | 130 | 66 / 64 / 0 | 2.869% |

All 16 mixture means were positive. Leaving one out at a time gives 2.464% to 3.087%. No run was omitted from the primary result. The three losses were 1,664 and 2,880 extra answers on DCLM baseline top 10% at 530M and 60M (both seed 2) and 1,664 on Dolma 1.7 without math or code at 150M (seed 15). Preserve changed one diagnostic on that last mixture at 530M seed 2, step 20,000, from PIQA to CSQA. Its training guarantee does not travel.

## Why the expensive proof saves so little

Large and Robust put BoolQ first. It accounted for **3,023 of 3,350 rejections**. Approvals also cost exactly the same. Only 327 offers could change the cost. When Large blocked on CSQA, moving it earlier saved 905,712 answers in aggregate. When Large blocked on OpenBookQA the saving was 581,496. Of the 24 changed diagnostics, ARC Easy lost 21 reports, WinoGrande two and PIQA one. CSQA gained 23 and OpenBookQA one. See `accounting.delta` in the [data](../results/shift.json).

Robust and Trained start with BoolQ, CSQA and OpenBookQA. That covers **3,243 rejections**, leaving 107 opportunities. Neither changed the other's first failure. Moving WinoGrande earlier saved 210,496 on 97 rejections. The remaining ten netted a loss of 7,884. Trained was cheaper on 50 runs, tied on 152 and dearer on six. Its mean saving before the proof fee was 0.430%.

| Choice over Robust | Gross saving | After paying 1,764,124 | After paying just 1,672,648 |
|---|---:|---:|---:|
| Trained | 202,612 | −1,561,512 | −1,470,036 |
| Best single order in hindsight | 219,168 | −1,544,956 | −1,453,480 |

One of the 40,320 orders uniquely minimized the pooled bill at 51,255,522. It visits BoolQ, OpenBookQA, CSQA, WinoGrande, ARC Easy, ARC Challenge, SocialIQA and PIQA in that order. Its price uses the test responses. The fee is charged once to the whole rollout. No charge is attached to a percentage. No claim about repeated rollouts or time savings follows.

## Follow-up after seeing the results

### The incomplete deployment log already rules out repayment

Use only the new Large log to bound each alternative’s bill. The [standalone calculation](../scripts/censored_bound.py) gives attainable endpoints. The maximum number of changes refers to the number of first-failure reports that could differ from Large. It need not occur at a price endpoint.

| Policy | Lowest bill | Observed | Highest bill | Most changes |
|---|---:|---:|---:|---:|
| Robust | 51,013,576 | 51,474,690 | 51,567,313 | 131 |
| Trained | 51,013,576 | 51,272,078 | 51,385,063 | 131 |
| Preserve | 52,660,230 | 52,662,073 | 52,665,588 | 1 |
| Small | 42,382,189 | 77,184,692 | 81,938,654 | 3,279 |

Subtracting the two separate ranges places Robust minus Trained between −371,487 and +553,737. The two orders actually face **the same missing answers**. Enforcing that gives the sharp interval **[−38,486, +270,832]**. Thus even its most favorable completion cannot repay the proof fee. The log cannot determine which order will be cheaper before charging for proof.

For each rejection enumerate the first failure under each order. A candidate must be the logged blocker or an earlier, unobserved task with a positive hurdle. Reject a pair if either order needs the other’s blocker to pass. All remaining pairs are feasible. Every task both orders reach now has the same required status and its charge cancels. For a hidden task reached only once, the shortest passing prefix contains the required hits first. The shortest failing one contains the requisite misses first. Round each to its batch boundary. Delay the final necessary hit or miss to the last item for the longest possible prefix. A zero hurdle costs nothing on a rejection.

Choose the favorable endpoint on every exclusive task, reversing the choice for subtracted terms. Each rejected model is fresh, future proposals are fixed and failure freezes the peaks. Thus the extrema add across offers. Different contrasts need not share extremizers. The [implementation](../scripts/shared_log.py) has an [exhaustive small test](../tests/test_shared_log.py) where separate subtraction admits a sign that a common completion rules out.

### How much flexibility would help?

Give the order selector all outcomes free in advance. Still require a genuine Record prefix to support each verdict with no later return to the model. For every scope except the last, solve the [subset recurrence](ORDERING-PROOF.md) separately within groups and add the minima. On each rejection the last selector can start with the cheapest failing task. This prefix is necessary and sufficient. Every selector pays the same initialization and approval charges. These are hindsight limits, with no charge for finding the order.

| Frequency of choosing a new order | Minimum answers | Headroom over Robust |
|---|---:|---:|
| Once across the panel | 51,255,522 | 219,168 |
| Per size | 51,127,298 | 347,392 |
| Per mixture | 51,093,992 | 380,698 |
| Per size and mixture | 50,639,646 | 835,044 |
| Per run | 50,440,538 | 1,034,152 |
| Per offer | 49,510,472 | 1,964,218 |

Of these selectors, only the last has headroom above the fee. An online policy would have to earn the gain without seeing the missing answers. The [calculation](../scripts/shift_flex.py) preserves item order, batch sizes and the need to be ready for another release. It allows different diagnoses. No statement about a method that can predict the winning order cheaply, change those rules or benefit on other workloads follows.

## Reproduce

~~~sh
python -B -S verify_shift.py
python -B -S verify_shift.py --json
bash shift.sh
REDUCE=1 WORKERS=3 bash shift.sh
~~~

The first two use the standard library and check the published summary against every offer. They link the fee to the recorded training search. Run `python -B -S verify_all.py` to check its purchases as well. The shell runs require the [replay environment](VERIFICATION-V2.md). Only the last needs the original 16 source archives (78,288,631,059 bytes). Set `OFFLINE=1` with a populated cache to prohibit downloads. Each replay uses a fresh directory.

- The previous 750M and 1B histories had been read. The earlier archive reducers skipped the smaller sizes. The names, steps, analysis and five orders were [fixed locally](SHIFT.md) before extracting those scores. The outcome digest in the verifier was added afterwards. There is no independent registration timestamp.
- All 208 smaller histories were present. There were no excluded singletons. All 6,372 positive checkpoints, including irregular endings, supplied **86,646,456** correctness bits on the same 13,598 questions. [Overlap checks](../scripts/shift_overlap.py) found no repeated complete hit vectors within the new group or against 2,842 older ones. One earlier singleton is represented by its saved digest. This comparison says nothing about disjoint training sets, numerical weights or item independence.
- The [producer](../scripts/shift_study.py) uses NumPy callbacks. The [verifier](../verify_shift.py) recomputes census decisions, per-task depths, switches and charges from the binary answers. It separately prices the task orders. The [summary](../scripts/shift_contrast.py) uses exact fractions through the 2% comparison. For the JSON, `runs[].changed` is relative to Trained. The aggregate `accounting.changed` and `accounting.delta` are relative to Large. `retrospective` holds the two additional checks after scoring.
- AI2 trained the models and recorded the underlying answers. See [data provenance](TRAJECTORIES.md#data-and-model-provenance). This study counts scores and makes no claim about wall time, the effect of size alone, new question sets, or responses to changed feedback.
