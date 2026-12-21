# Keep the answers, restart the order

The [restart experiment](RESTARTS.md) allows a complete transcript between prespecified groups of offers. A challenger can depend arbitrarily on completed groups. Within a group the chooser receives only pass or block. **One run still has probability at most 1/40 of any incorrect verdict.**

## Conditions

Fix the labeled tasks, decision rule, offer budget $E$ and group boundaries before the run. Make a fresh, independent uniform permutation of each task for every group. Each comparison in that group starts at the beginning of the same task orders, with fresh test statistics and denominator $d=40E$.

- At a boundary the chooser can learn past questions, answers, costs, stopping evidence and previous orders. It cannot learn anything about the next orders. Any private randomness of the chooser is independent of the auditor’s draws.
- Until the next boundary, keep IDs, timing, depths, failing tasks, cache hits, evidence and scorer state out of model selection. The incumbent changes exactly when the challenger passes. Its identity is determined by choices and verdicts.
- Each challenger has fixed answers per item once chosen. A surviving model’s answer function cannot change at a boundary, even for unobserved items. Its cache retains previously purchased answers, keyed by model and item. A cache hit replaces scoring only when the new order requests that item. It cannot skip a draw, prioritize an item or carry evidence into another comparison.

## Where conditioning is valid

Consider a group of $m$ offers. Condition on the full past at its entrance, including the surviving incumbent and its cache, and fix any independent randomness used by the chooser. Even a history containing an earlier mistake is allowed. The new orders still have their original law.

From this actual state, imagine the chooser receiving the correct **census** verdict after every offer in this group. This determines one sequence of at most $m$ fixed pairs. For each such pair the [paired audit bound](DIFFERENCE.md) gives probability at most $1/d$ of disagreement with its own census. A passing pair can only be falsely blocked, a failing pair only falsely cleared.

If the first error in this group is at position $i$, the chooser has followed that census sequence through pair $i$. The error therefore implies an error on the corresponding fixed pair using the same orders. Take a union over the fixed pairs **without conditioning on earlier verdicts in this group**. Those verdicts may already select particular permutations. The argument needs only the marginal bound for each pair given the past at group entrance.

Writing $A_g$ for any error in group $g$ and $H_g$ for the history at its entrance, we obtain

$$
\Pr(A_g\mid H_g)\le \frac{m_g}{40E},
\qquad
\Pr\left(\bigcup_g A_g\right)
\le\sum_g \mathbb E[\Pr(A_g\mid H_g)]
\le\frac{\sum_g m_g}{40E}\le\frac1{40}.
$$

On scoring failure, charge the attempt and end the entire run without approval. Otherwise an observable abort could supply extra feedback within a group. Unreached groups contribute zero errors. Do not redraw a group until it passes. Restarts supply new randomness within the original budget. Multiple runs or selecting a policy after replay require separate accounting.

## A finite check where disclosure matters

The [test](../tests/test_restart_proof.py) uses three offers in groups of one and two, so $d=120$. For complete enumeration it uses a **toy** task of 17 items, batches of seven and a 12% tolerance. Three losses fail. Two perfect models pass the first offer after 14 draws. Disclose its ordered prefix.

1. Offer a model missing exactly the three unseen IDs.
2. If it blocks, keep the perfect incumbent and offer a model missing the first three disclosed IDs. If it passes, promote it and offer a perfect recovery.

An independent rational calculation and the paired auditor agree on every placement of three losses against a perfect reference. Only the word with losses in the final three positions passes. Reusing the disclosed order therefore guarantees a wrong pass on offer two.

With a restart each of the $\binom{17}{3}=680$ final triples is equally likely. Two distinct triples cause the possible first errors, so the run risk is exactly $2/680$. Given a correct block on offer two, the third pair’s error probability rises from its fixed-pair value $1/680$ to $1/679$. The change illustrates why the proof takes its conditional bound at group entrance.

~~~sh
python -m unittest discover -s tests -p "test_restart_proof.py" -v
~~~

The test uses its own controller and cache around the production paired test. The [phase implementation](../src/incumbent.py) exposes completed offer records at a boundary. A trusted scorer may supply the corresponding completed logs. An in-process callback provides no isolation by itself. The theorem assumes ideal independent permutations. Public replay seeds reproduce costs on immutable archived answers. They cannot support adaptive selection that can inspect future draws. The study measures the cost of permitting disclosure while keeping the challenger schedule fixed.
