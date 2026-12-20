# Reconsider the order after one more batch

December 20, 2026. The first [selective purchase rule](ACQUISITION.md) cost 3,251,057 out of 3,296,406 available extra decisive answers in the large-first training log. In a two-task counterexample it spent 32 batches where one would have sufficed. This amendment fixes a second procedure in response to those results. Both panels and the four learned orders are known. This is an engineering comparison on fixed data.

## Same objective, smaller steps

Continue to seek the exact minimum historical cost and lexicographically first minimizing permutation for each of the four logs separately. Keep the same scoring, fixed proposals, batch size, hurdles, item order and measurement units. Start from each original censored log, without the queries of the other methods. The procedure receives that log and a scorer callable. It does not receive the answer key, the previously found orders or the earlier acquisition transcript.

After buying a batch, update the exact lowest possible pooled cost for each permutation. At a still unresolved prefix with $h$ hits and $u$ misses the cheapest future pass costs $\rho(q+u)$ from the beginning of the task. The cheapest failure costs $\rho(n-q+1+h)$. Reuse the [suffix recursion](ACQUISITION-PROOF.md) with these updated values. Select the first order minimizing the new lower bound. Finish only when every task visited by that order through the actual first failure on each rejection has a known status and price.

Each unresolved rejection under this order contributes one candidate, the first still unpriced task before any known failure. Compute that row’s highest possible cost minus its lowest. The highest occurs when every unresolved task passes on its last answer. Divide the difference by the number of answers left in the candidate task. Pick the largest ratio, then the larger difference, then the earliest run and offer. Buy one more whole batch on that candidate. This priority uses neither predicted answer rates nor the true improvement the purchase will achieve.

## Evaluation

Count additional answers and calls. Include incomplete final prefixes. Verify final decisions using the purchased prefixes alone with an independent lower-bound calculation. Compare against the full archives only after recovering a decision. Replaying the priority choices themselves requires the original algorithm. Compare against the whole-vote search, the all-prices cost and an instance-specific necessary cost for any procedure that always identifies the order **and** its bill. The priority is a heuristic and might cost more. Report all four outcomes.
