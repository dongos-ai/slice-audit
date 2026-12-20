# Can five bits cost less than a whole plan?

A local, exploratory design written before computing the new replays. The [incumbent panel](DECISIONS.md), its results, the [five-bit failure](STRATA.md) and the [full-word design](COVERAGE.md) are known. The following comparisons reuse that panel. They change no earlier rule or threshold.

## What the controller receives

Choose a fixed prefix length of 256 and 32 exchangeable groups for each task. The only additional report per task after an offer is the index of one group with the fewest **planned** slots in that prefix. The controller knows neither that count nor the full word. All [other isolation requirements](COVERAGE-PROOF.md) apply. For all eight tasks, this is 40 bits per offer. The motivating single-task example uses five.

Start with a uniform order for each task. Break ties uniformly among minimizing eligible groups and call the chosen group the marker. At the next offer choose a new uniform marker among **all** eligible groups, including the old one. Exchange the two group names throughout the old planned word. Keep the item orders within groups fixed. The new marker remains a minimizer. Do not break ties again. Repeat, independently across tasks. Select models before disclosing the current markers. On failure charge the attempt and end the run.

Test two mathematical claims. Under ideal private draws the current order remains uniform given the earlier markers on the hypothetical census path. For two prespecified consecutive prefixes of 256 answers for the same model with an empty cache, the expected additional purchases should attain the minimum among protocols preserving this conditional uniformity and reporting a minimizer. There is no corresponding optimality claim at adaptive stopping times.

## Constructed test

Use the [same 2,048 questions, 32 groups, 62 losses, two offers and denominator 80](STRATA.md). Verify that uniform tie breaking alone leaves the earlier lower bound unchanged when the order is simply reused. Compute the mean minimum count exactly using the group generating function. Compare expected overlap under the exchange rule, whole-word refresh, fresh orders and unsafe sharing. Enumerate small spaces, including ties and a residual group, to check conditional uniformity and optimal overlap. Demonstrate adaptive selection with real API calls on the constructed responses.

## Pricing the permission on the archive

For a task of size $N$, give 32 groups consecutive blocks of $\lfloor N/32\rfloor$ local IDs. Any remaining IDs form an extra fixed group that can never be reported or moved by the exchange. The full-word comparison uses this same partition. These artificial groups carry no demographic or semantic interpretation.

Run four policies on the 518 checkpoints and 500 offers of the incumbent study. Use 32 paired repetitions in each of the same 18 runs, the same batches of 64, tolerance, promotion, unconditional error budget and cache accounting. The archived model sequence does not respond to the messages. This prices permission to disclose. Only the constructed test actually uses the report for selection.

1. Fresh independent orders, matching the original bills.
2. Full planned words refreshed every offer, retaining private within-group orders.
3. Exchange the two group labels and report only the new marker.
4. Verdict-only sharing, matching the original bills.

Use the original shared seeds for private orders and the original fresh per-offer seeds for words or marker draws, using independent task streams. On the first offer exchange uses the shared item order and samples only a tie index. A single implementation must never expose these public seeds as private random draws.

The primary contrast is one minus the total paid answers under exchange divided by those under full-word refresh, within each training run, averaged equally over runs. Report every policy's cost against fresh, requests before cache credit, errors, final disagreement and the number of runs favoring exchange against full words. Use the same 10,000 whole-run resamples for descriptive intervals. Report unfavorable results. Reconstruct every order, stopping decision and paid identity independently from the reduced archive. No wall-time, sensitivity, deployment or population-level claims.
