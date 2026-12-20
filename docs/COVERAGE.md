# How much of the question order must change?

This is an exploratory method study on the [incumbent panel](DECISIONS.md). We know the original results and the [five-bit counterexample](STRATA.md). The [restart comparison](RESTARTS.md) is specified. The present extension reuses the same panel and does not amend either experiment. This plan is recorded locally before computing new coverage-policy bills.

## Release a planned coverage report

Fix a partition of each task's item IDs before drawing any orders. Keep a uniformly random private order within every group for the entire run. For each offer draw an independent, uniform sequence of group labels with the right multiplicities. Interleave the private orders using that sequence. Run the existing paired audit with denominator $40E$ for the $E$ offers, a batch of 64 per active task, and the original three-point tolerance.

After the verdict, let the selection team see the **planned sequence of group labels** on every task. The labels in the first 64 positions describe the planned first batch. Those in the first 256 describe a fixed window even if the task stopped at 128. Disclose no stopping depths, outcomes beyond the verdict, sampled IDs beyond what the planned labels imply, costs or timing. The report may include the index of the least represented group among the first 256 positions. An actual stopping report requires a different protocol. This method cannot justify disclosing it.

The reasoning to test is that each current order remains uniform conditional on all preceding label sequences, while reusing private orders maximizes the overlap within each group at given depths. That claim concerns fixed realized depths. It does not imply optimal expected cost with adaptive stopping.

## Comparisons

Use the existing 518 checkpoints, 500 offers, eight tasks, 32 draws for each of the 18 training runs. Keep the original challenger sequence and follow actual promotions, including mistakes. The controller receives no extra data for selecting models in this replay. We are pricing a permission, without claiming that any real training team uses such reports.

- Use a single group, then 8, 32, 128 and 512 groups per task, then one label per item. For $g$ groups, assign zero-based local item $i$ of $n$ to $\lfloor i\min(g,n)/n\rfloor$. These are artificial balanced slices in item order. They do not represent semantic subpopulations.
- The primary comparison is **32 groups vs fresh**, motivated by the five-bit example. Report all other resolutions without choosing one after seeing the results. Report how much of the verdict-only saving survives. Include cache hits, paid scores, extra requests before cache credit, errors and final model disagreement.
- In each repetition, restrict the original shared permutation to each group to generate the private orders. Read the current label sequence from the original fresh permutation. A single group must match the original shared audit exactly. Singleton groups must match fresh, including every depth, bill, verdict and incumbent.
- Subtract each policy's total paid scores divided by fresh scores from one within each run. Average equally over training runs. Reuse the incumbent study's 10,000 whole-run bootstrap indices, report the descriptive 95% interval, range and number of runs saving scores. Replays sharing the same checkpoints supply no new training runs.
- Check the label disclosures and purchases independently. Also derive the expected overlap on the constructed 2,048-item task at a fixed depth of 256 in both offers, with 32 groups of 64. Keep that analytic calculation separate from stopping-time measurements.

The order guarantee assumes ideal private draws, a fixed suite, fixed item answers and no other feedback channels. Public replay seeds serve only to reproduce these workloads. No new threshold for acceptance and no speed claim.
