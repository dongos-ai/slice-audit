# How many missing answers does a decision need?

December 20, 2026. Retrospective extension of the [incomplete-log study](CENSORED-RESULTS.md). Full archives, best orders and robustness results are already known. This fixes the purchase algorithm and reporting before the new acquisition replays. Learning from a test log makes the resulting order specific to the test history. No transfer claim for these results.

## Inputs and goals

Keep the 35 training and 18 transfer runs **separate**. For each panel use each of the two simulated Record logging orders separately. Keep the eight tasks, within-task item order, batches of up to 64 and post-offer thresholds fixed. The observer sees no costs or bits beyond the log. Extra information may be bought by extending an unvisited task from its beginning, one whole batch at a time. Each answer costs one. No model, item or known relation connects hidden bits across cells. Keep all proposals fixed even if the first disclosed failure changes.

Distinguish three uses of a log.

1. Without new answers minimize worst-case bill, as in [Censored](CENSORED.md).
2. Learn the **first lexicographic minimum** pooled historical bill and its order over all 40,320 permutations. Count purchases separately from the historical bill. No promise of minimum additional purchases.
3. Learn **all 40,320** historical bills. On every rejected offer, buy the decisive prefix of every skipped task with a positive threshold. Price the best and worst possible extra cost and the cost on the stored answers. Compare with buying every remaining answer.

## Search rule for the second use

At the beginning of each round compute the smallest possible cost of each order over all completions of the currently unobserved cells. For each rejected challenger work backwards. At a previously resolved failure replace the running cost with its measured depth. At a resolved pass add its depth. A zero threshold passes for free. At any unresolved positive threshold take the cheaper of failing in the earliest possible batch, or passing in the earliest possible batch and paying the remaining cost. Add approved work and initialization once.

Pick the first order with minimum lower endpoint, breaking ties by original task index. Replay that order on every rejected offer. Visit runs and offers in log order. Pay for a skipped positive-threshold cell only when it is reached, stopping at its first decisive batch. Stop the offer at the first failure. Keep every purchased decision and depth. If that order's measured cost equals its lower endpoint from **before this round**, stop. Otherwise repeat with the tighter information. Reaching an already resolved order may end with zero purchases.

## What must verify

Report each panel and logger, all rounds, additional answers and number of cells, historical optimal bill, and the comparison to acquiring every price. Replay scorer requests in order with a separate implementation. Check cost and lexicographic ties against full-information enumeration. Include negative results and counterexamples to conflating the three objectives. Answers here are logged correctness bits from checkpoints already evaluated on a fixed suite. The costs describe counterfactual purchases. They do not measure new model executions, wall time, or future savings.
