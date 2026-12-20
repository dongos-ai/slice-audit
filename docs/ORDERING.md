# Does a task order travel?

December 20, 2026. Local design record. The [first-failure study](PRICE-OF-ORDER.md) on the 18 development and 17 additional runs is known. Reversing the task order on those panels removed much more work than optimizing model visits. This motivates a new test. Only the public file metadata of the [three test archives](ordering.json) has been used here. The fitted permutation and its simple competitor will be fixed separately **before** obtaining their responses. There is no external registration.

## Keep the same release decision

Use [Record](RECORD.md) with batch size 64. Keep the eight tasks, suite identities, within-task order, first nonzero checkpoint as the initial model, every subsequent offer, and the same per-task high-water rule with allowance $\lfloor 3N/100\rfloor$. A pass must retain enough information to handle another model, even at the last step. Work is a distinct paid answer for one model and one item. Count initial work. Stop a rejection at the first failing task in the specified order. The name reported on a rejection can change, as can the responses requested. **No promotion decision can change** on the same sequence of offers. An external chooser reacting to the first failed task could supply a different sequence. There is no claim in that setting.

## Learn from the prior panels

Pool all 35 eligible runs in the two peak panels, charging one per answer. Fit one task permutation that minimizes the pooled Record bill exactly by dynamic programming over subsets. Break ties lexicographically by the eight original task indices. The dynamic program should agree with independent exhaustive pricing of all 40,320 orders. Keep these controls.

1. Small first, the original order with ties by task index.
2. Large first, its exact reverse. This is the **primary comparator** because it already beat small first on both earlier panels.
3. A simple rate rule. On training offers ultimately rejected, measure for each task the number of failures divided by the total answers that task would need to resolve its comparison if always visited. Sort descending, leaving all zero-failure tasks tied at the end. Ties use original task index. Fit once.
4. The cheapest fixed order chosen with hindsight on the pooled new data. Separately compute the sum of per-run optima. These controls are unavailable to a release team at the time of selection. Also report the uniform average over all permutations and the number of test orders strictly cheaper than the trained order.

Score all four operational permutations through the callback interface, checking the bill for each offer, identity of each first failure, verdict, promotion state and switch count. A training tie between a control and the chosen order remains a tie. Compare identical trajectories on every arm. No additional optimization using test responses.

## Transfer

Use the same DataDecide revision and the three different named data mixtures in the new manifest. These vary filtering and pretraining composition in the same families. They are other models on **the same questions**. Use the standard 750M and 1B seed groups, including irregular training steps. Require all available nonzero records and exact suite alignment. List absent runs or singletons with fewer than two usable checkpoints and keep them out of all costs. Do not replace an unavailable run. A malformed archive, changed digest, changed ordering or inconsistent answer is a technical failure. Preserve and repair technical failures before repeating the same check.

Primary statistic is the mean across eligible runs of $1-\text{trained bill}/\text{large-first bill}$. Publish paired differences and signs, both aggregate totals, results by mixture, results by size and the mean after omitting each of the three mixtures. Use the descriptive 95% percentile interval of the run mean over 10,000 paired resamples (Python Random with seed 47519, sample with replacement via randrange, linearly interpolated quantiles, lexicographic run order). Runs with related training and a shared evaluation suite need not be independent. Use this interval as a stability diagnostic on the measured runs.

Call this a material gain over large first only if at least 15 runs qualify, all mixtures and both sizes appear, every correctness check passes and the lower endpoint exceeds 0.02. Report the other operational contrasts as descriptive. Count how often the named first failure changes. Include the worst run. No claim of faster GPU inference or generalization to new tasks, training families or future adversaries.
