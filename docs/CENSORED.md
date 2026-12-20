# What can a release team learn without buying the missing answers?

December 20, 2026. A retrospective test on the [task-order study](ORDERING-RESULTS.md). All full-data results are already known. This fixes how to simulate incomplete logs before running the new fit. The comparison cannot produce a new held-out claim.

## Exactly what the team gets

Take the same 35 training trajectories and 18 transfer trajectories. Run [Record](RECORD-PROOF.md) in batches of 64 in the original **large-first** order. Repeat separately with **small first**. For each offer retain only the paid count, model and decision metadata, first failure if any, per-task depths and post-offer thresholds. The first bill includes the initial model. On a rejection the thresholds equal those before the decision. Stop at the first failure. Do not buy extra answers for estimation.

For these deterministic orders the log tells us the result and price of every task through the first rejection. Later tasks are unobserved. Unknown answers can vary freely, with fixed item order and no sharing of bits across models or tasks. Keep every proposal fixed if feedback changes. The goal is to match the verdict of a complete census, with and without the additional obligation to preserve the logged first failure on every completion.

## Decisions before inspecting hidden answers

For each logger, use only its training logs. Find the order minimizing the largest possible pooled bill over all consistent completions. Find the corresponding minimum under the obligation to preserve first failures. Choose the lexicographically first minimizer by original task index. Keep the full-data optimum, logger and full-data failure-rate rule as controls. Test without changing the training selections on the 18 later trajectories. A robust saving on past logs carries no automatic guarantee on new models.

Compute sharp intervals on both panels, how many reports could change, actual bills and observed changes after revealing the hidden answers. Check the two fits by exhaustive enumeration, comparing all 40,320 training orders to an independent subset solver. Demonstrate attainability by actually completing hidden tasks and running Record, including zero thresholds, partial final batches and an initial rejection. Compare against an intentionally naïve shortcut that counts unseen tasks as free passes. Report when the pessimistic answer is simply to keep the current order.

Never use oracle prices to select the log-only fits. Count the cost of obtaining training data separately. A public archive that already contains the answers and a production workload that would have to pay for them present different choices. No wall-clock or inference-speed claim follows from this calculation.
