# Does a decision learned from an incomplete log travel to smaller models?

Local design, December 20, 2026. The full archives were already cached. The earlier reducers accepted only 750M and 1B checkpoints. This extension uses the other, smaller sizes on those same data mixtures and questions. The [inventory](size-shift.json) fixes the outer member names and step numbers before extracting their smaller-model responses for this comparison. The training panels, transfer study and purchase experiments are known. This record has no external timestamp. It cannot turn familiar mixtures into new training families.

## Which histories enter

Use every pinned source in the union of the four original archives, the three chain archives, three incumbent archives, three peak archives and three order-transfer archives. Match the 16 hashes, the archived case of each inner directory, the complete step ledger, the eight task names, lengths and question identity digest. Use all size labels below 750M, all archived seeds and all available strictly positive steps. Include irregular final steps. Exclude an entire history only if fewer than two positive steps are present. Report absent combinations relative to the union and excluded singleton steps. Keep duplicate answer vectors, report their incidence and check overlap with the earlier 750M and 1B histories. Do not use similarity to drop rows.

The name-only scan of 78,288,631,059 source bytes found **208** qualifying smaller histories. Each mixture has seed 2 at 4M, 20M, 60M and 90M and seeds 2, 14, 15 at 150M, 300M and 530M. The positive-step counts across mixtures are 92, 202, 395, 384, 1,491, 1,747 and 2,061 respectively. Require all 6,372 checkpoints, 6,164 offers and 30,820 policy decisions. A full census has 86,646,456 binary scores. There are no smaller singletons or missing histories relative to this union. The original 750M and 1B histories are listed for separation and never enter the new estimates.

Treat a missing member, changed byte digest, invalid choice, task mismatch or incorrect output as a technical failure. Preserve the failed attempt, fix the technical fault and rerun the same plan. No replacement archives or data-dependent exclusions.

## Fixed choices

Replay [Record](RECORD-PROOF.md) with batches of up to 64, the original task-local item order, and the same three-percentage-point peak allowance at every size. Count initialization. Assume an unknown final horizon and charge all cleanup on the final promotion. The first positive checkpoint starts the account. Keep all future offers fixed after both approval and rejection. Check every policy against a fresh, exhaustive count of all task scores. Check its first blocker, exact purchase depths, per-offer cost and model switch count. Different diagnostic feedback must not affect the identity of later offers.

| Name | Task indices | Source |
|---|---|---|
| Large | 2 1 6 5 7 3 0 4 | Earlier primary comparator |
| Small | 4 0 3 7 5 6 1 2 | Earlier default |
| Robust | 2 3 4 1 7 6 0 5 | Minimax from the incomplete large-first training log |
| Preserve | 2 1 6 7 3 0 4 5 | Same log, keeping the first failure on every training completion |
| Trained | 2 3 4 7 1 0 5 6 | First exact minimum for the full training panel |

Fit no new order. The [training log](CENSORED-RESULTS.md) covered 35 runs and 998 offers. Robust coincides exactly with the [full-data failure-rate order](FITTED-ORDER.md), so this compares use of the same permutation obtained from a cheaper source. No inference isolates a benefit of the minimax training algorithm over that full-data rate rule. No guarantee about changed diagnostics on new histories is assumed, even for Preserve.

## Two decisions

**Primary.** Is Robust materially cheaper than Large? On each run compute one minus its Robust bill divided by its Large bill. Average runs equally within each mixture, then average the 16 means. Keep ties. Report paired wins, ties, losses and pooled totals. Compute the percentile interval of 10,000 bootstrap means from resampling all 16 whole mixtures with replacement. Draw from lexicographically sorted mixture names with Python Random(47520).randrange and linear interpolation at indices 0.025 and 0.975 times 9,999. Call the improvement material here only if the lower endpoint strictly exceeds **2%**, every listed eligible run is present, all 16 mixtures have data and every correctness check passes. This threshold is inherited from the earlier [transfer study](ORDERING.md), whose failure stands. Families, recipes, tasks and seeds overlap, so the interval is a stability summary across mixtures.

**Price of evidence.** Give both choices the original training log. Robust required zero additional answers. Certifying Trained and its exact training bill cost 1,764,124 more in the [batch search](ACQUISITION-RESULTS.md). Evaluate one rollout over all the new runs. Sum Robust minus Trained answer counts, subtract that cost **once**, and report whether net savings are positive, zero or negative. Compare gross savings with the 1,672,648 necessary-cost lower bound. This second comparison concerns procedures that always identify both the training winner and its exact bill. A heuristic returning the same order by chance need not pay it. Do not subtract this cost from a percentage or from each run.

Only after scoring all five fixed rules, compute the best single permutation on the pooled new data with exhaustive enumeration of all 40,320 prices. Compare the headroom from Robust to that optimum with each fee. If this headroom is too small, even a selector given hindsight at that fee could not recover it on these runs. This is a diagnostic for common fixed orders. A policy that changes tasks across runs is outside that bound.

## Explain ties and reversals

Report descriptive results by mixture, model size, leaving out each mixture, and by earlier use. Label the six incumbent and peak sources as fit, the three ordering sources as transfer and the seven remaining sources as earlier. Also show the result excluding all six fit mixtures. Retain observed seed weights within each mixture and, at a given size, include only represented mixtures. Include Small and Preserve comparisons, signed changes in the first reported task, and the Trained versus Robust contrast without the acquisition charge.

For Large versus Robust, count rejections before and after their common first task, BoolQ. For Robust versus Trained, use their common prefix BoolQ, CSQA and OpenBookQA. Approvals and rejections within the shared prefix must have equal bills. Attribute signed differences to the reference order’s first failure. Reconstruct the attainable ranges of each order from the new Large log alone and check them against the realized bills. Do not use those ranges to select a deployment order. Keep the scope to historical answer counts. No GPU timing, serving benefit, independent question set, effect of model size alone or deployment claim follows.
