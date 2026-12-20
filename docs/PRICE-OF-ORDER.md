# Where does the cost above the minimum come from?

Exploratory follow-up on the [task-peak data](PEAK-RESULTS.md). All trajectories, audited decisions, payments and the free-choice proof costs are known. The additional panel is reused. There is no new holdout, forecast of performance elsewhere or revision to the earlier tests. This local record specifies an exact accounting exercise before computing its new optima.

## Five nested costs

Keep the supplied model order, correctness bits, three-point tolerance rounded down in counts, task order and the [first failed task](RECORD.md). For each trajectory measure the following quantities in distinct model and question pairs.

1. **Verdicts.** Minimum number of arbitrary answers forcing just the complete ship or block sequence. Use the earlier [minimum certificate](PEAK-PROOF.md).
2. **First failure.** Minimum arbitrary answers forcing all the verdicts and the first failed task on each rejection. All earlier tasks on that offer must pass. Later tasks need no witness.
3. **Order.** Same disclosure, with paid items restricted to a prefix of the actual order within each model and task.
4. **Batches.** Same prefixes rounded to whole groups of 64, with the final short group allowed. Reoptimize jointly under that restriction.
5. **Online.** The actual purchases of Lazy at batch size 64. It has no access to unseen responses, either in this offer or a future one.

The first four optima may use perfect knowledge to choose what to reveal. The revealed values alone must force the specified outcome for **every completion** of all remaining values. They are offline certificate costs. They require no specific query or eviction policy. Each difference between adjacent rows prices the added restriction in this order. An attribution can change if the order of restrictions changes.

Use both panels separately. Give primary results with tasks ordered by increasing size then task index. Also reverse that order. Compare the original one-item Lazy payments with the corresponding unbatched ordered minimum. Retain every eligible run, the excluded single checkpoint, short runs and any violations. Give pooled and run-level costs and state which restrictions dominate. No tuning or significance tests. Charge switches separately as in [the previous analysis](RECORD-RESULTS.md).

## Independent checks

The forward algorithm must return explicit hit and miss witnesses or prefix depths. A separate checker should validate the witnesses and recalculate the minima. For ordered purchases, compare forward and backward recurrences and exhaustive search on small cases. For arbitrary items, compare independent bounds and exhaustive enumeration. All costs must be integers. A feasible but nonminimal certificate gives only an upper bound. Preserve such discrepancies and any repairs.
