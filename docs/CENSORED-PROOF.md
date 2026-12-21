# What can an early stop hide about another order?

**One way to fill the missing answers makes every fixed task order as expensive as possible.** This lets a release team minimize its worst bill from [Record](RECORD-PROOF.md) logs alone. A separate guarantee can keep the same first failure on every rejected offer.

[Study design](CENSORED.md) · [Estimator](../src/censored_order.py) · [Three-task example](../examples/censored_order.py) · [Tests](../tests/test_censored_order.py)

## From 13 answers to 7 or 8

Give A, B and C one question each. The initial model gets all three right. The logger checks A B C. Its first challenger fails A, leaving B and C unseen. Each of the next three passes A and B and fails C.

| Order | Initial | First offer | Next three | Total | First failures that could change |
|---|---:|---:|---:|---:|---:|
| A B C, logged | 3 | 1 | 9 | 13 | 0 |
| C A B, minimax | 3 | 1 or 2 | 3 | 7 or 8 | 1 |
| A C B, preserve | 3 | 1 | 6 | 10 | 0 |

In C A B, the first offer stops on C if it fails there, otherwise on A. If both missing answers pass, the four rejections cost three times the position of C plus the position of A. Putting C first and A second minimizes that bill. To guarantee the first report still says A, put A before both unseen tasks. Then C belongs second.

## What stays fixed

Pool valid histories with the same suite, logging order, batch size and item order within each task. Hold the challengers fixed even if a different failure is reported. Each model has fixed Boolean answers. Unseen answers on skipped tasks can vary freely across tasks and challengers, with no shared bits to reconcile.

For a task of size $n$, the hurdle is $q=\max(0,p-\lfloor3n/100\rfloor)$ where $p$ is the highest accepted hit count so far. On a rejection the recorded **post-offer** hurdle is also the prior one. The logged failure $f$ still fails if reached. An earlier failure can only reject the same model sooner. An approval passes every task and pays the same [cleanup cost](ORDERING-PROOF.md) to establish the next hurdles in any order. Induction preserves every verdict and hurdle. Count initial models and approvals once in a constant $B$, including initialization billed on a first rejection.

## Sharp bills for one order

On each rejection the log fixes the depth of every task through $f$ if visited. Later tasks with $q=0$ pass for free. Call the remaining unseen tasks $H$. For each of these, round a required count to $\rho(x)=\min(n,b\lceil x/b\rceil)$ for batch size $b$.

- **Lower.** In the proposed order, try stopping at $f$ or at any member of $H$ before it. Pay every earlier pass at its recorded depth or, if hidden, $\rho(q)$. Add the recorded depth of $f$ or the hidden failure cost $\rho(n-q+1)$. Take the cheapest stop. These are the earliest possible decisive hit and miss counts. All hits on hidden passes and all misses on the chosen hidden failure attain them.
- **Upper.** Pay through $f$, charging $n$ for each hidden positive hurdle encountered. No task can cost more and no rejection can run farther. In **every** cell of $H$, place $n-q$ misses followed by $q$ hits. Failure is impossible and the last required hit arrives on the final question. This same completion works for all orders.

Sum the row bounds and add $B$. The constructions affect only skipped cells on rejected models, so each endpoint is attainable across the history. Intermediate bills can have gaps.

The lower witness can depend on the order. With unit batches, log X F Z of sizes $(4,1,4)$ and hurdles $(4,1,1)$. One challenger passes X and fails F. Excluding initialization, Z F X costs as little as 2 only if Z starts with a hit. Z X F costs as little as 4 only if all four Z answers miss. Passing Z there costs at least 6.

## When can a report change?

Count rejections with **any** member of $H$ ahead of $f$. This is the third value from `price(order)`. All misses on every hidden task attain that many changed reports simultaneously. The upper-price completion changes none. To preserve every report on every completion, require $f$ before each member of $H$ on every row. These constraints follow the logging order, so they cannot cycle. Every preserving order has an exact bill.

## Solve once for all completions

Under the common upper completion, sum task $t$'s cost if visited over rejections with logged failure $f$ into $W_{ft}$. With remaining tasks $R$, exactly the rows with $f\in R$ still pay. Choosing $t$ next therefore gives the recurrence

$$
V(\varnothing)=0,\qquad
V(R)=\min_{t\in R}\left[\sum_{f\in R}W_{ft}+V(R\setminus\{t\})\right].
$$

For `preserve=True` exclude choices with a required predecessor still in $R$. Break ties by smallest task index for the lexicographically first optimum. The subset search takes $O(k^2 2^k)$ time for $k$ tasks. Add $B$ to the full-set value. Both searches allow the logger, so neither worst bill exceeds the logged bill.

Let $\sigma_*$ minimize that upper bill, $z_+$ be the common completion and $C$ count paid answers. For every feasible order $\sigma$ and consistent completion $z$,

$$
C(\sigma_*,z)\le C(\sigma_*,z_+)\le C(\sigma,z_+).
$$

This is a **pure saddle point**. Even if a team randomizes over feasible fixed orders and keeps its draw secret, averaging the right inequality leaves the same lower bound on its worst expected bill. The single order $\sigma_*$ attains it.

[Enumeration](../scripts/censored_bound.py) checks all orders for up to eight tasks. [Witness replay](../scripts/censored_witness.py) fills skipped cells and reruns Record while checking the original transcript. These are retrospective bounds for fixed offers. They give no time estimate or guarantee for new challengers, adaptive proposals or adaptive task selection.
