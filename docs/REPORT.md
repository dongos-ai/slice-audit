# How much of a regression suite do we need to run?

A model update can improve average accuracy while breaking requests users already depend on. This study asks a specific question. On a fixed, labeled suite, **does any locale lose more than 5% of its previously correct answers?** The threshold is an experimental compatibility rule. The severe examples in [the failure analysis](FAILURE.md) illustrate why a product might need stricter rules.

## Primary result

Across **64 fine-tuned updates**, 42 violated the rule and 22 passed. **15 of the 42 violations came with higher aggregate accuracy.** The focused procedure used an average of 2,468 candidate evaluations compared with 4,253 for a uniform sequential procedure with the same statistical error budget. That saves 42.0% of the baseline calls, or 10.38 percentage points of the 17,204 eligible rows per update. The 95% interval for the latter difference was **9.04 to 11.73 points**.

There was **one false clearance** of a failing update in 5,376 such audits and zero false blocks in 2,816 audits of passing updates. The uniform procedure made neither error on this panel. The [original decision rule](PROTOCOL.md) passed. A passing result supports a reduction in calls under that risk budget. It does not establish an improvement in accuracy, equivalence of error rates or safety on future traffic.

![Calls by update type, including two regimes where the screen cost more](../results/figure.svg)

## What the audit actually does

The reference model got 17,204 of 22,358 held-out examples right. Those are the only rows we can lose. Within each locale, check the 128 smallest margins between the reference's two most likely classes. If a locale is approaching its blocking count, check up to 512 more in the most suspicious locale. Count every observed error. Never extrapolate the targeted sample. If that count alone proves a violation, stop immediately.

Otherwise freeze the screened rows, subtract their observed failures from the count needed to block, and sample without replacement from the uninspected rows. Use exact integer hypergeometric comparisons at six preselected looks. A statistical pass requires all locales to clear. See [the proof](METHOD.md) and [the callback implementation](../src/gate.py).

The two directional risk limits are each 2.5% **for one fixed candidate** under fresh randomization. They are analytic bounds, independent of how often a particular error happened in these runs. For 155 actual or baseline suffix conditions, an [independent path count](../results/risk_checks.csv) found maximum boundary probabilities of 1.7664% for clearing a bad locale and 0.2338% for blocking a good one. The latter is below the per-locale allocation of 0.3125%. A sequence of release attempts needs its own risk accounting.

## Design and challenge tests

- **Before test access** we compared 27 screen settings and one unscreened configuration on 18 development updates, with 12 orders each. The [selected screen](../results/pilot.csv) used 2,621 calls against 4,080 for uniform. Both recorded zero pilot errors. The control and screening settings were then frozen locally.
- **Data split.** Eight parallel locales of MASSIVE 1.1, 60 intent labels. Translation families stay in one split. The overlap filter removed 918 development rows and 1,434 test rows. The training reference used 69,088 examples and the update pool held 23,024 others. Identical text filtering cannot rule out paraphrases or prior exposure during pretraining. [Inputs and attribution](DATA.md)
- **Intervention.** Freeze eleven multilingual MiniLM layers and update the final transformer block plus a classification head. Each candidate starts from the same reference. Vary the number of steps, learning rate and share of training mass directed toward a locale or domain. Every candidate is trained. No artificial flip injection. Domain updates were absent from the development grid.
- **Inference.** Average each update's 128 paired randomizations before resampling the eight columns within each of the eight update regimes, with 20,000 bootstrap replicates. Resampling reflects the chosen panel composition. These 8,192 trials are neither independent checkpoints nor 8,192 deployment decisions. Changing the prevalence of each regime can change the conclusion.

### A strong baseline and two ablations

| Audit | Mean calls | On passes | On violations | False clears | False blocks |
|---|---:|---:|---:|---:|---:|
| Full eligible census | 17,204 | 17,204 | 17,204 | 0 | 0 |
| Uniform sequential | 4,253 | 3,717 | 4,534 | 0 | 0 |
| Random priorities, same pursuit | 4,969 | 4,558 | 5,185 | 0 | 0 |
| Margin screen without pursuit | 4,115 | 3,749 | 4,307 | 1 | 0 |
| **Screen and pursue** | **2,468** | **3,854** | **1,742** | **1** | **0** |

Random screening made things worse. Removing the extra targeted batches erased most savings. The advantage persisted on the 16 domain updates at 9.70 points of the eligible suite. Removing each regime in turn gave mean savings from 5.70 to 12.24 points. These are descriptive sensitivities. [All decisions](../results/trials.csv.gz) · [All 64 updates](../results/updates.csv) · [Breakdown by locale](../results/locales.csv)

The method used fewer calls on 45 of 64 updates. Its largest gain was update 45, with 1,408 calls versus 10,203. Its largest cost was update 8, with 3,259 versus 2,441. Conditional on this specific mix within passing and failing updates, the two mean costs would meet at about 4.7% failing updates. This is only a reweighting calculation. A different distribution of distances from the 5% boundary could move that crossover dramatically.

### Equal budget, no inferential guarantee

At exactly 4,301 calls, the point-estimate policies below block when an estimated locale rate exceeds 5%. The targeted variants fully count half of each group's budget in ranked order, then use uniform draws to estimate remaining failures. They have no sequential guarantees. All compare to the same exact census.

| Policy | Misses / 5,376 | False blocks / 2,816 |
|---|---:|---:|
| Uniform without stratification | 233 | 337 |
| Proportional stratification | 211 | 358 |
| Low reference margin | 209 | 251 |
| Development disagreement by locale and margin bin | 242 | 237 |

A fixed slice that looks cheap under average cost can still be expensive near the release threshold. The comparison is between these implementations. It does not rule out better fixed-budget estimators.

## Study of the miss and a stricter alternative

The same Hindi-focused update, number 20, cleared on repeat 3 and was blocked on repeat 0. It improved accuracy by 0.46 percentage points, yet 104 of 1,994 previously correct Korean predictions failed. The first blocking count was 100. A random sample of 512 remaining requests contained only seven errors. [Reconstruct the exact calculation and see two direction reversals](FAILURE.md).

After observing this case we recorded a [follow-up plan](FOLLOWUP.md). The conservative version interleaves all eight ranked lists, blocks only on witnessed counts, and requires a census to clear. It agreed with the full decision on **64 of 64** updates, catching number 20 after 4,352 calls. Mean calls were 7,538 overall, 2,475 on violations and 17,204 on passes. This saved 56.2% versus always taking a census. It has no sampling error on fixed deterministic responses. That statement follows from the count rule. It is stronger than empirical agreement. [Per-update counts](../results/witness.csv)

### Four new reference fits

We refit four additional reference models with different head initialization, dropout and minibatch order, then generated 64 updates per reference with fresh update seeds. Each update had 32 fresh audit repetitions per method. No screening parameters changed.

| Reference seed | Blocked | Higher accuracy yet blocked | Focused calls | Uniform calls | Saved share of eligible rows | False clears, focused / uniform |
|---|---:|---:|---:|---:|---:|---:|
| 80032 | 43 | 13 | 2,139 | 3,885 | 10.10 points | 1 / 0 |
| 80033 | 35 | 8 | 2,630 | 4,126 | 8.66 points | 0 / 0 |
| 80034 | 36 | 10 | 2,366 | 4,048 | 9.76 points | 0 / 1 |
| 80035 | 39 | 10 | 2,203 | 3,732 | 8.83 points | 0 / 1 |

Neither method falsely blocked a passing update in these four panels. The reduction in calls persisted, while the first panel's apparent edge for uniform on errors did not persist consistently. These panels share pretraining and examples. They do not enlarge the original confidence interval or provide independent task replications. [Summary and denominators](../results/parents.csv) · [Individual updates](../results/parents_updates.csv) · [Training records](../results/parents_training.csv)

## Measured GPU workload

These measurements used an RTX 5070 Ti, FP32 and a maximum length of 32 tokens. For each of eight preselected updates, each method used repeat 0's order three times. We varied method order and warmed the paths. The timer starts with loaded weights and reference scores. It includes building the eligible sets, ranking, selecting batches, tokenization on the ordinary path, running the model, synchronizing and deciding. Every requested predicted class was compared to the offline panel after timing. **All 2,356,608 class checks across 288 timed trials agreed.** Training and loading are outside the timer.

| Path | Batch | Policy | p50 / p95 ms | Rows/s | Peak allocated MB |
|---|---:|---|---:|---:|---:|
| All layers | 128 | Full | 2,086 / 2,456 | 8,115 | 593 |
| All layers | 128 | Uniform | 579 / 1,483 | 8,012 | 592 |
| All layers | 128 | Focused | 191 / 822 | 7,679 | 592 |
| All layers | 32 | Full | 5,376 / 6,516 | 3,118 | 528 |
| All layers | 32 | Uniform | 1,300 / 4,932 | 2,880 | 528 |
| All layers | 32 | Focused | 460 / 1,998 | 3,093 | 528 |
| Cached prefix | 128 | Full | 240 / 305 | 69,187 | 1,679 |
| Cached prefix | 128 | Uniform | 58 / 153 | 67,942 | 1,678 |
| Cached prefix | 128 | Focused | 21 / 100 | 64,607 | 1,678 |

The gain comes from evaluating fewer rows. The focused method processed fewer rows per second than full inference at batch 128. It was also slower than uniform on some updates. On passing update 8, mean elapsed time with all layers at batch 128 was 415 ms versus 295 ms. The cache required 2.257 seconds and 1.105 GB of tensor storage up front. Changing the encoder prefix invalidates that cache. Peak here means PyTorch allocated bytes, excluding driver and unrelated allocations. With 24 timings per row, the tails are descriptive. This is a local serial workload. [All timings](../results/timings.csv) · [Summary including cached batch 32](../results/timing_summary.json) · [Training environment](../results/machine.json)

## Transfer to published language model outputs

A [separate transfer check](TRANSFER.md) replays ten hypothetical model migrations from the [WILD dataset](https://huggingface.co/datasets/kensho/WILD), grouping 22,382 shared items into eight benchmarks. We excluded 57 duplicated keys. Six other models supplied difficulty scores in place of unavailable logits. This uses existing item correctness and token counts. No fresh language model inference or provider API calls took place.

Nine migrations violated the chosen rule, including seven with higher accuracy. Across ten comparisons the focused method used 6.848 million recorded input and output tokens versus 9.994 million for uniform and 62.463 million for full eligible scoring. Neither sampled method made a decision error. The 31.5% token saving versus uniform assumes the six-model prior is already available. Generating it would cost 45.409 million tokens, requiring about **145 comparable migrations** to recover at this average saving. For identity migrations, focused used 8.976 million versus uniform's 4.506 million. Token units are an accounting proxy across different tokenizers and serving systems. This is neither an inference benchmark nor a ranking of providers. [Pair-level results](../results/transfer.csv) · [Accounting](../results/transfer.json)

## Decision

Use the deterministic variant when a missed suite violation is unacceptable and the model is fixed. Uniform sequential testing is attractive for mostly clean updates with an accepted statistical error budget. For a queue rich in regressions, a cached signal and a clearly defined risk allowance, the focused method merits a shadow evaluation. A production decision would still require stable model responses, a representative release history, separate safety tests and agreement on the cost of each kind of mistake.
