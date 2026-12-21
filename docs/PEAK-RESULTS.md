# Preventing cumulative regressions on eight fixed tasks

[Compare two promotion paths](../peaks.html) · [Study design](PEAKS.md) · [Scorer](PEAK-ONLINE.md) · [Minimum certificate](PEAK-PROOF.md) · [Cost of switching](RECORD-RESULTS.md)

**On 498 new offers the peak rule blocked 45 releases the local rule would have approved.** It approved 309 offers, compared with 354 for the local rule. There were no approvals exclusive to the peak rule. Each followed its own sequence of promotions. The peak rule compares with the best accepted count separately on each task. A manager who wants to limit cumulative regressions must choose a different rule from one who cares only about the last model.

**Lazy saved 0.5188% over Commit on average across the 17 additional runs. It missed the 2% materiality requirement.** It used fewer model and question pairs on every run. That small saving came with 9,795 extra model switches. A [follow-up](RECORD-RESULTS.md) shows how much of the saving survives a stronger comparator that reads each model in one visit.

## How a locally acceptable update can fail

In the development trajectory Falcon with CC, 750M seed 2, the first disagreement is at step 48,750. On BoolQ, the peak setter at step 12,500 got 2,033 of 3,270 right. The current incumbent at 47,500 scored 1,952. The challenger scored 1,890. The allowed drop is 98. The local loss of 62 passes. The loss of 143 relative to the peak fails. [Replay the example](../examples/peaks.py). The two later paths can then have different incumbents.

Each decision must match a census given **any completion** of the unseen fixed answers. A promoted model can still have unknown answers. For each task the number of observed hits is a lower bound, and task size minus observed misses is an upper bound. Lazy buys a batch from the challenger when no possible earlier peak can yet settle the decision at its current depth. Otherwise it may revisit a previous release to narrow the peak interval. Commit completely scores each promotion. Eager also fully scores each passed task on a challenger that eventually fails. Complete reads all answers. These four policies are compared on exactly the same offers.

## Costs and evidence

| Panel | Method | Paid | Switches | Partial at vote | Revisit offers | Older scores |
|---|---:|---:|---:|---:|---:|---:|
| Additional | complete | 7,002,970 | 498 | 0 | 0 | 0 |
| Additional | eager | 6,291,246 | 498 | 188 | 0 | 0 |
| Additional | commit | 6,186,443 | 498 | 189 | 0 | 0 |
| Additional | lazy | 6,152,777 | 10,293 | 498 | 381 | 145,994 |
| Development | complete | 7,043,764 | 500 | 0 | 0 | 0 |
| Development | eager | 6,594,821 | 500 | 212 | 0 | 0 |
| Development | commit | 6,486,577 | 500 | 212 | 0 | 0 |
| Development | lazy | 6,456,743 | 10,568 | 500 | 361 | 140,798 |

A purchase is one previously unread model and question pair. Partial means a challenger was still incomplete when the offer closed. The first offer includes initialization. Revisit offers and older scores count calls to older models after the first offer. Switches count identity changes between consecutive scorer calls. Initial loading is free. Counts include every complete trajectory. There are no measured seconds in this table.

The pooled additional comparison saved 33,666 answers out of 6,186,443 (0.5442%). The primary comparison instead averages the fractional savings per run. The following 95% intervals describe 10,000 paired resamples of whole runs. Shared questions, training methods and data sources limit population inference. Only the first row carries the primary test.

| Panel | Order and batch | Mean saving | Interval | Runs cheaper | Minimum | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| Additional | Small first · 64 | 0.5188% | 0.4076% to 0.6314% | 17 / 17 | 0.0070% | 0.9363% |
| Additional | Large first · 64 | 0.6505% | 0.5825% to 0.7217% | 17 / 17 | 0.4378% | 0.9626% |
| Additional | Small first · 1 | 0.6420% | 0.5083% to 0.7677% | 17 / 17 | 0.0052% | 1.0492% |
| Development | Small first · 64 | 0.4783% | 0.3649% to 0.5922% | 18 / 18 | 0.0362% | 0.8067% |
| Development | Large first · 64 | 0.7017% | 0.5937% to 0.8309% | 18 / 18 | 0.3351% | 1.5463% |
| Development | Small first · 1 | 0.5947% | 0.4633% to 0.7270% | 18 / 18 | 0.0375% | 1.0103% |

[Independent replay](../verify_peaks.py) reconciles census verdicts, the first blocking task, prices and model switches. The audit checks component by component that at each completed offer all Lazy purchases are contained in Commit's, and all Commit purchases in Eager's. This is stronger than a difference in the final totals. It does not say an individual offer will be cheaper. A return visit can buy answers another policy already bought.

## An offline lower bound

Suppose a verifier may select any subset of answer bits after seeing all answers. Only the disclosed bits can be used as evidence. Every completion of all the other bits must give the entire recorded peak verdict sequence. This calculation allows scattered items, incomplete batches and a choice of which failing task to prove. The [certificate construction](PEAK-PROOF.md) and [independent lower bounds](../scripts/peak_bound.py) agree for every eligible trajectory. The 17 additional runs need at least **4,298,786** bits in total. Lazy purchased 6,152,777. The gap of 1,853,991 includes the costs of fixed order, batching and uncertainty. It is not a saving available to an implementable policy.

For a concrete test, run these commands in the project root with Python 3.10 or later.

~~~sh
python -S scripts/peak_receipt.py export minimum.json --results results
python -S scripts/peak_receipt.py check minimum.json
python -S verify_peaks.py --exact --json
~~~

The standalone example reveals 162,516 bits for DCLM baseline 25% with Dolma 1.7 75%, 1B seed 2. The other answers remain question marks. An auditor can still reconstruct all 27 verdicts. The last command checks actual answers, all witnesses and the lower bounds. Reconstructing the original source matrices is a separate [publisher replay](VERIFICATION-V2.md#rebuild-the-peak-study).

## The additional panel

The [three pinned archives](peaks.json) contained 515 usable checkpoints and one other nonzero checkpoint. On the first reduction the earlier loader rejected an empty sequence of offers. Dolma 1.7 without math or code, 1B seed 4, contained only step 57,500. It cannot supply a challenge. The [original design](PEAKS.md) requires at least two steps per trajectory. The new reducer records the [single checkpoint, item count, suite identity and answer digest](../results/peak_inputs/ineligible.csv), and checks the rest of the same source files unchanged. The original loader still requires the expected trajectory identities for the earlier panels. No mixture was substituted. All 17 retained trajectories match the nominal cadence.

Each row reports the actual two census paths and the 64-item small-task-first algorithm. There were no peak-only passes, including on development.

| Mixture · size · seed | Offers | Local pass | Peak pass | Only local | Commit | Lazy | Saving | Minimum proof |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dclm-baseline-25p-dolma1.7-75p-1B-2 | 27 | 17 | 11 | 6 | 295,379 | 294,214 | 0.394% | 162,516 |
| dclm-baseline-25p-dolma1.7-75p-1B-4 | 27 | 25 | 23 | 2 | 347,529 | 344,275 | 0.936% | 306,932 |
| dclm-baseline-25p-dolma1.7-75p-1B-5 | 27 | 19 | 17 | 2 | 292,424 | 290,500 | 0.658% | 231,566 |
| dclm-baseline-25p-dolma1.7-75p-750M-14 | 22 | 8 | 8 | 0 | 295,028 | 294,037 | 0.336% | 126,244 |
| dclm-baseline-25p-dolma1.7-75p-750M-15 | 22 | 2 | 2 | 0 | 271,616 | 271,597 | 0.007% | 55,538 |
| dclm-baseline-25p-dolma1.7-75p-750M-2 | 50 | 42 | 38 | 4 | 650,202 | 646,395 | 0.586% | 515,866 |
| dolma1.7-no-math-no-code-1B-2 | 27 | 22 | 15 | 7 | 279,086 | 277,484 | 0.574% | 207,171 |
| dolma1.7-no-math-no-code-1B-5 | 27 | 21 | 20 | 1 | 327,353 | 324,594 | 0.843% | 271,588 |
| dolma1.7-no-math-no-code-750M-14 | 22 | 14 | 13 | 1 | 291,528 | 290,649 | 0.302% | 182,551 |
| dolma1.7-no-math-no-code-750M-15 | 22 | 14 | 13 | 1 | 275,045 | 273,829 | 0.442% | 181,646 |
| dolma1.7-no-math-no-code-750M-2 | 50 | 45 | 33 | 12 | 525,583 | 522,572 | 0.573% | 447,417 |
| falcon-with-cc-top-20p-1B-2 | 27 | 19 | 18 | 1 | 348,593 | 346,690 | 0.546% | 247,376 |
| falcon-with-cc-top-20p-1B-4 | 27 | 25 | 25 | 0 | 379,456 | 375,991 | 0.913% | 332,749 |
| falcon-with-cc-top-20p-1B-5 | 27 | 19 | 19 | 0 | 374,668 | 372,894 | 0.473% | 261,517 |
| falcon-with-cc-top-20p-750M-14 | 22 | 13 | 10 | 3 | 292,261 | 291,462 | 0.273% | 149,391 |
| falcon-with-cc-top-20p-750M-15 | 22 | 12 | 9 | 3 | 280,023 | 279,094 | 0.332% | 138,253 |
| falcon-with-cc-top-20p-750M-2 | 50 | 37 | 35 | 2 | 660,669 | 656,500 | 0.631% | 480,465 |

## The development panel

The initial comparison used 518 checkpoints and 500 offers. It had already revealed 44 cumulative declines. Its five irregular trajectories include the two missing initial stretches, the missing step 60,000 and extra steps 58,852 and 63,599 in the [incumbent study](DECISION-RESULTS.md#what-entered-the-panel). All available nonzero steps were retained. This table does not add evidence to the primary comparison.

| Mixture · size · seed | Offers | Local pass | Peak pass | Only local | Commit | Lazy | Saving | Minimum proof |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dclm-baseline-top-10p-1B-2 | 27 | 26 | 22 | 4 | 377,690 | 374,978 | 0.718% | 296,445 |
| dclm-baseline-top-10p-1B-4 | 27 | 24 | 23 | 1 | 369,002 | 366,162 | 0.770% | 308,090 |
| dclm-baseline-top-10p-1B-5 | 28 | 26 | 16 | 10 | 377,014 | 376,082 | 0.247% | 224,956 |
| dclm-baseline-top-10p-750M-14 | 9 | 9 | 8 | 1 | 126,453 | 125,569 | 0.699% | 106,145 |
| dclm-baseline-top-10p-750M-15 | 9 | 7 | 6 | 1 | 134,725 | 133,818 | 0.673% | 83,096 |
| dclm-baseline-top-10p-750M-2 | 51 | 36 | 34 | 2 | 692,585 | 688,016 | 0.660% | 473,097 |
| dolma1.7-no-reddit-1B-2 | 27 | 24 | 22 | 2 | 344,729 | 341,984 | 0.796% | 294,457 |
| dolma1.7-no-reddit-1B-4 | 26 | 24 | 21 | 3 | 328,304 | 326,158 | 0.654% | 281,184 |
| dolma1.7-no-reddit-1B-5 | 27 | 11 | 11 | 0 | 221,577 | 220,453 | 0.507% | 156,078 |
| dolma1.7-no-reddit-750M-14 | 22 | 10 | 10 | 0 | 288,793 | 287,581 | 0.420% | 149,218 |
| dolma1.7-no-reddit-750M-15 | 22 | 13 | 11 | 2 | 231,893 | 231,329 | 0.243% | 155,271 |
| dolma1.7-no-reddit-750M-2 | 50 | 24 | 22 | 2 | 659,895 | 657,613 | 0.346% | 329,596 |
| falcon-with-cc-1B-2 | 27 | 25 | 24 | 1 | 357,993 | 355,105 | 0.807% | 319,654 |
| falcon-with-cc-1B-4 | 27 | 16 | 16 | 0 | 358,643 | 357,061 | 0.441% | 226,923 |
| falcon-with-cc-1B-5 | 27 | 18 | 15 | 3 | 372,909 | 371,960 | 0.254% | 213,470 |
| falcon-with-cc-750M-14 | 22 | 3 | 3 | 0 | 284,637 | 284,534 | 0.036% | 65,223 |
| falcon-with-cc-750M-15 | 22 | 17 | 13 | 4 | 306,429 | 305,705 | 0.236% | 183,841 |
| falcon-with-cc-750M-2 | 50 | 19 | 11 | 8 | 653,306 | 652,635 | 0.103% | 197,407 |

The source is AI2's [DataDecide](https://arxiv.org/abs/2504.11393). These are archived responses on a shared evaluation suite. No model was retrained. Earlier approvals can change subsequent comparisons. The rule controls only observed performance on these labels. It makes no claim about test contamination, unseen inputs or release safety outside these tasks.
