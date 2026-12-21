# Pricing every order can cost more than proving one best

[Design](ACQUISITION.md) · [Results](ACQUISITION-RESULTS.md) · [Single-order search](../src/learn_order.py) · [All orders](../src/acquisition.py) · [Example](../examples/learn_order.py)

Run [Record](RECORD-PROOF.md) on a fixed sequence of candidates with one logging order. A failed task ends an offer. A later task may have no observed answers. The goal is to recover costs **on the same history** if the team had used different task orders. We count the cost of obtaining that information separately from the costs being recovered.

## A decision that needs one bit

Take three one-question tasks A, B and C. The approved initial model gets all three right, so a new model must get all three right. Each column below is a challenger. A dash means the log bought no answer.

| Observed under A, B, C | x | y | z | w |
|---|---:|---:|---:|---:|
| A | 0 | 1 | 1 | 1 |
| B | — | 1 | 1 | 1 |
| C | — | 0 | 0 | 0 |

Initialization costs three answers. The four offers cost 1, 3, 3 and 3. To beat 13, try C first. If x fails C, order C, A, B costs seven, the absolute minimum of three initial answers and one per offer. C must come first for y, z and w to cost one each. Among orders starting with C, this one is lexicographically first.

One new answer settles the question on this completion. It never reveals x on B. To price **every** order we still need that bit. B, A, C pays either one or two for x. Without any extra answers C, A, B already has cost in [7, 8] on all completions. Thus choosing a robust order, learning a cheapest order and recovering all bills have different information needs. [Run the example](../examples/learn_order.py) with no answer for x on B anywhere in the scorer.

## Observation model

Use the same fixed histories, hurdle updates and item order as in the [incomplete-log argument](CENSORED-PROOF.md). Answers on different unobserved model-task items can be filled independently. This is a statement about feasible completions, without a probability model. Any new observation must extend the item's task prefix by a whole batch, shortened only at the end. There is no free knowledge about duplicate labels, task relations or answers in another run.

On an approval every order has the same charge, because establishing the future clipped thresholds requires the same cleanup. On a rejection the logged failure remains a failure in any completion. Hence every order rejects too and leaves the thresholds unchanged. Changing diagnostic feedback must not change the next challenger.

For a task of size $n$ with hurdle $q$, a prefix decides the task as soon as it contains $q$ correct answers or $n-q+1$ incorrect ones. Zero passes immediately. Let $\rho_n(k)=\min(n,b\lceil k/b\rceil)$ for batch size $b$. For $q>0$, the earliest passing and failing observations cost $p=\rho_n(q)$ and $f=\rho_n(n-q+1)$. A full batch may bury the decisive answer. It is still paid in full.

## Certifying one optimum

For a fixed permutation read a rejected offer from right to left. Starting at zero, let $V$ denote the lowest possible suffix bill. Update by the following rule.

| Current task | New suffix bill |
|---|---:|
| Known pass with price $d$ | $d+V$ |
| Known failure with price $d$ | $d$ |
| Unknown, positive hurdle | $\min(f,p+V)$ |
| Zero hurdle | $V$ |

Each choice for an unvisited cell is attainable by starting with all misses or all hits as needed. Induction on the suffix gives the exact minimum for this permutation. Summing across rows gives $L(\pi)$ because rows have disjoint unknowns. Different permutations can achieve their minima on different completions. A common minimizing completion is unnecessary.

Select the lexicographically first minimizer $\pi$ of $L$. Replay that order. On each rejection buy only the decisive prefix of any unobserved task reached before stopping, including the failure itself. Cache its price and outcome. Let $B(\pi)$ be the now-known bill.

* If $B(\pi)=L(\pi)$ using the **pre-purchase** lower bound, every remaining completion has $B(\sigma)\ge L(\sigma)\ge B(\pi)$ for every $\sigma$. Every lexicographically earlier order has a strictly higher lower bound.
* If $B(\pi)>L(\pi)$, at least one previously unobserved task must have been resolved. An order whose visited outcomes were all known would already have had its exact price. Recompute the affected lower bounds and repeat.

With $H$ initially hidden positive-hurdle cells, at most $H+1$ rounds suffice. Each task is acquired at most once. The procedure's total extra purchases can never exceed the price of learning all bills. It can pay for tasks that a different search would avoid. No minimality claim is made for its own acquisition cost.

The [implementation](../src/learn_order.py) holds one pooled vector of $m!$ integer lower bounds, plus the permutation indices and the observed task summaries. It vectorizes the backwards calculation, subtracts a changed row's old vector and adds the new one. It supports up to eight tasks, so the largest vector has 40,320 entries. The [independent checker](../scripts/learn_certificate.py) works from the left. All orders sharing a prefix are consecutive, so it updates an entire range when no suffix can alter that prefix's minimum.

## What one exact decision must cost

Consider the lexicographically first true optimum $\pi_*$ on one fixed completion. To report both its order and its exact bill, **every** always-correct procedure must pay for the decisive prefix of each initially hidden positive-hurdle task reached along the actual $\pi_*$ paths. To see this, keep earlier outcomes on such an offer unchanged. If the task remains undecided, either of the two last-bit completions below is possible. The passing completion must still pay for at least one failure later in $\pi_*$ because the original blocker is later. That makes the price of $\pi_*$ different on the two completions. Even if a different order would win on one completion, the same reported pair cannot be correct on both.

Summing those necessary depths gives an instance-specific floor. The floor may be zero even when additional evidence is necessary to rule out other orders. The [checker](../scripts/learn_certificate.py) evaluates this floor from the full history only **after** reconstructing the purchases.

### A 32-fold gap in the stated search

Two tasks have sizes 2,100 and 64. Use batches of 64. The initial scores are 2,100 and 2, so the hurdles are 2,037 and 1. The logged order starts with B, which fails with 64 misses. The hidden A answers are all hits. Trying A first could also cost just 64 if its first batch is all misses. It wins this optimistic tie by task index. Resolving A takes 2,048 purchases, after which B first wins.

In fact the first 64 answers already rule out an A failure in that batch. Even one hit suffices. Every possible A-first bill must now exceed 64 on this offer. Zero purchases cannot rule out the all-miss tie. The exact minimum cost of learning the order and bill here is one batch. This [constructed test](../tests/test_learn_certificate.py) explains why the historical optimum alone does not prove efficient acquisition.

## Why every price requires every hidden vote

Consider any still-undecided skipped task $t$ on a rejection. The logged first failure $g$ has a known, strictly positive price $d_g$. If the observed prefix of $t$ has $h<q$ hits and $u\le n-q$ misses, append exactly $q-1-h$ hits and $n-q-u$ misses. This fills all but one position. Two completions differing only on that last bit both buy $n$ answers on $t$. One fails there. The other passes there.

Put $t$ first and $g$ second. The two bills for this rejection differ by exactly $d_g$. All other offers can stay the same. Even a pooled bill remains ambiguous. This applies at any stopping point of an adaptive acquisition strategy. Therefore a strategy that always identifies **all** permutation bills must resolve every hidden positive-hurdle task, even if it never needs to print its verdict.

Buying each such prefix until the first decisive batch is sufficient. The observed decisions and charges now allow every order to be simulated. For the hidden cells $t$ let $D_t$ be that realized depth. Conditional on an initial log, the exact extra purchase cost is $\sum_t D_t$, with sharp limits

$$
\sum_t \min(p_t,f_t)\ \le\ \sum_t D_t\ \le\ \sum_t n_t.
$$

Choose the cheaper initial run of hits or misses separately for the lower endpoint. Use the two final-position completions above for the upper endpoint. This lower bound concerns exact identification under unrestricted missing answers and batch prefixes. It does not price approximate decision making, unrestricted side information or adaptively retrained challengers.
