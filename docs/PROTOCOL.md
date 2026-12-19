# Slice Audit · frozen evaluation design

Local design freeze on 2026-12-19 UTC, after the development pilot and before evaluating the official test split. No external preregistration.

## Decision and metric

Given a fixed, labeled compatibility suite, block a proposed classifier update if **more than 5% of previously correct examples in any one of eight locales become incorrect**. The denominator for locale g is the number N_g correct under the fixed reference, so the first blocking count is floor(N_g/20)+1. This policy is a chosen engineering tolerance. It is not a fairness standard or a claim about future users. Net accuracy can increase while the rule fails. A release still needs separate quality and safety checks.

## Fixed population and interventions

Use MASSIVE 1.1 with en-US, de-DE, es-ES, fr-FR, hi-IN, ar-SA, ja-JP, ko-KR and the original train/dev/test partitions. Assert disjoint translation IDs. Remove empty normalized strings and rows duplicating any earlier partition after Unicode NFKC, case folding and stripping non-alphanumeric characters. Keep within-partition duplicates. No inference that parallel utterances are independent. Analyze the test population as fixed.

Use the pinned multilingual MiniLM checkpoint. Keep the first eleven layers fixed. Train the final transformer block and an intent head for two passes over three quarters of training IDs. The other quarter supplies all update minibatches. Use grouped ID split seed 9103, model seed 80031, 32 tokens, batch size 128. No test prompt, label or prediction enters training. No claim that pretraining was free of overlap. Rerun all 64 updates independently from the same reference, seed 78000+100×row+column, zero-based. Columns index the eight locales or in the final two rows the eight intent prefixes alarm, audio, calendar, email, music, news, transport and weather. A focused draw uses the designated locale or domain, otherwise draw from the entire update pool. Sampling with replacement.

| Row | Type | Focus share | Steps | Block learning rate |
|---:|---|---:|---:|---:|
| 0 | General | 0 | 12 | 0.000005 |
| 1 | General | 0 | 32 | 0.000010 |
| 2 | Locale | .50 | 48 | 0.000020 |
| 3 | Locale | .90 | 64 | 0.000040 |
| 4 | Locale | .98 | 96 | 0.000060 |
| 5 | General | 0 | 100 | 0.000030 |
| 6 | Domain | .25 | 32 | 0.000015 |
| 7 | Domain | .70 | 64 | 0.000035 |

The head rate is 20× the block rate. Only rows 0–5 had analogues in the 18-update dev pilot. Rows 6–7 are transfer stress tests and still count in the primary comparison. Retain all updates. These are controlled perturbations of a real model, with no manual flip injection.

## Policies and budgets

Use the fixed pilot winner from the grid in results/pilot.csv. In each locale, count failures on the 128 lowest reference logit margins among previously correct examples. Count them exactly rather than extrapolating. Pick the locale with the highest fraction of its first blocking count already found, breaking ties in listed order. When at least 30% has been found, continue down that list in up to four batches of 128. Stop when any locale has a deterministic witness. Otherwise freeze all measured prefixes, deduct known failures from each blocking count, and independently shuffle each remaining population. Compare against the same procedure with zero screening. No policy sees unseen candidate results.

Inspect still-active remainders at 128, 256, 512, 896, 1280, 1792 draws or exhaustion. Use one-sided integer hypergeometric tail comparisons. Per fixed candidate, allocate false release risk 1/40 over six looks per locale, using intersection-union logic, and false block risk 1/40 over eight locales and six looks. Eliminate resolved locales. Charge the full submitted batch even on early termination. Exhaustion is exact. Also compare a random-ranked probe, a screen without focused continuation, and the cost of evaluating every reference-correct example.

For context use point-estimate gates at exactly floor(0.25×total previously correct) queries, using global uniform sampling, proportional locale stratification, and a risk-ranked census plus a random suffix extrapolated within each locale. Use dev-update disagreement as an alternate risk model fitted on dev only. Those point decisions have no error guarantee. Count all candidate rows queried. Prior reference scores are available to every method. Measure data preparation, including screening overhead, separately from training.

## Primary test

For each candidate, average the paired difference in fraction of previously correct rows evaluated (no-probe minus focused) over 128 independent randomizations. Seed 900000+1000×candidate+repeat for each candidate, same key for paired suffix streams. Count the candidate, not its repeats, as the comparison unit. Equal-weight the 64 updates. Form a 95% percentile interval with 20,000 bootstrap resamples of the eight columns within each fixed update row, seed 817. Condition on this reference, suite and update design. Also drop each regime in turn.

Claim a material cost reduction if the lower endpoint exceeds **five percentage points** of eligible calls, there are at least eight safe and eight blocking candidates, and empirical conditional false-release and false-block frequencies for the proposed procedure are each at most 2.5%. The analytic guarantee concerns fresh audit randomness conditional on one fixed candidate. Bootstrap uncertainty describes variation across this update experiment, not proof of risk control. Report the number of updates with net accuracy gains despite blocking, smallest and largest cost changes, and contrary evidence.

## Systems check

For at least one preselected update per row, submit actual on-demand subsets, compare each requested predicted class to the stored full predictions, and measure elapsed time including set construction, selection, slicing, tokenization, forward passes, synchronization and the statistical decision. Preload weights and reference metadata. Alternate and warm methods; record raw repeats. Compare against full evaluation of the reference-correct population, including a cached-prefix setting as a counterexample to naive savings claims. Report batch sizes, GPU memory, throughput and latency separately from statistical query counts. Do not silently count a lookup as inference. Any change of class due to batching invalidates the corresponding timing comparison.
