# Reveal planned coverage and keep reusing answers

After each verdict the auditor can disclose **the entire planned sequence of group labels** for every task. The next challenger can depend on those sequences and the verdicts. Redraw the label sequences at every offer and keep the order of items inside each group private. Under the conditions below the probability of any wrong verdict in one run remains at most **1/40**.

## Which information may leave the audit?

Fix the panel, decision rule, offer limit $E$ and a partition of each task’s items before sampling. For each group draw a uniform order of its items once. For each offer draw a fresh uniform word of group labels per task, with each label repeated as often as its group size. All these random draws are mutually independent. At each occurrence of a label take the next item from that group’s order. Reset all cursors and evidence at the start of each offer.

Commit both models before revealing anything about the current word. Each selected model must have fixed answers per item, including unseen items. Run the ordinary [paired test](DIFFERENCE.md) at $d=40E$. Read a cached answer only when the test requests that model and item. Future labels and answers cannot guide bets, order or stopping.

After the verdict, any function of the planned words is allowed. For example, report counts in the first 64 planned positions of **every** task, even if a task stopped sooner. Under the [paired test](../src/difference.py), every task enters the first round. The first $\min(64,N)$ planned labels therefore describe the actual paired evaluations on a task of size $N$ for a completed offer with batch size 64. Some answers may have been cached. A longer planned prefix can include unevaluated items. The choice of what to report must itself depend only on permitted information. Truncating at actual stopping depth could reveal outcomes. Give the controller no additional access to queried IDs, within-group ranks, task decisions, timings, costs, cache hits or scorer state. A singleton label itself identifies a planned item, so the protocol cannot promise anonymity.

## Why the next comparison is valid

For a task of size $N$ with group sizes $n_j$, every item permutation has exactly one decomposition into a label word and within-group orders. Its probability on a given offer is

$$
\frac{\prod_j n_j!}{N!}\prod_j\frac{1}{n_j!}=\frac{1}{N!}.
$$

Let $W_i$ collect the planned task words for offer $i$. Fix the controller’s external inputs and randomness independent of the audit. Imagine feeding it **census verdicts** and the same coverage reports. Given only $W_1,\ldots,W_{i-1}$, this hypothetical controller either stopped or has a fixed pair for offer $i$. Indeed, each earlier census verdict follows from the selected pair’s complete answers. No within-group order is needed to compute it.

Let $A_i$ mean that the sampled test on this hypothetical pair, using the actual orders, disagrees with its census. Set $A_i$ false if there is no such pair. Conditional on the earlier words, the shared private orders and $W_i$ retain their independent uniform laws. The decomposition above and the fixed-pair bound give

$$
\Pr(A_i\mid W_1,\ldots,W_{i-1})\le 1/(40E).
$$

Until its [first error](FEEDBACK.md), the actual controller sees exactly the hypothetical history. A first error at $i$ therefore implies $A_i$. Averaging each bound and summing gives

$$
\Pr(\text{any error})\le\sum_{i=1}^{E}\Pr(A_i)\le 1/40.
$$

Do **not** condition on earlier sampled verdicts or on reaching offer $i$. Either may select particular private orders. Conditioning on the current word would also destroy the uniform item-permutation argument.

## Six items and two offers

Take groups $A=\{a,b,c\}$ and $B=\{d,e,f\}$. Suppose their private orders are `bac` and `fde`.

| Planned word | Item order | First three requests for a common model |
|---|---|---|
| `AABABB` | `bafcde` | `b a f` |
| `BBAAAB` | `fdbace` | `f d b` |

After seeing the first word a controller could target group $B$, the minority in its first three positions. Given that word alone, the chance that the next planned prefix of three misses $B$ entirely is still $1/\binom{6}{3}=1/20$. The two illustrated prefixes reuse `b` and `f`. Four distinct answers cover six requests. These are illustrative fixed depths.

For one model and task, write $c_{ij}$ for the number of requests in group $j$ on offer $i$. With an initially empty, retained cache and prefix requests, the paid count is exactly $\sum_j\max_i c_{ij}$. Each group contributes nested prefixes. One group per task recovers fully shared orders. Singleton groups recover fresh orders with exact cache hits. Intermediate partitions need not rank monotonically by cost because depths and release paths can change.

## What is the best overlap at fixed depths?

Given both label words and the requested prefix lengths, any cache must buy at least the larger count from every group. Sharing private orders attains that lower bound simultaneously for all prefix lengths. This is an ex post statement. Changing the orders can also change which models and depths occur.

Prespecify two offers that both request the same model, starting with an empty cache. Use fixed depths $a,b$ and group size $s_j$. Let $X_j,Y_j$ be the counts of group $j$ in the two planned prefixes. They are independent hypergeometric variables because their words are independent. The expected number of answers reused on a common model is

$$
\mathbb E\sum_j \min(X_j,Y_j)
=\sum_j\sum_{r\ge 1}
\Pr(X_j\ge r)\Pr(Y_j\ge r).
$$

The expectation averages over both planned words without conditioning on selection, continuation or stopping. For example, take groups of one and two items and use depth one. The expected overlap is $(1/3)^2+(2/3)^2=5/9$. If the controller proceeds only after the singleton label comes first, the conditional chance of reuse falls to $1/3$. Previously cached requests can give further hits.

Each survival probability counts subsets of the given depth with at least $r$ members of that group. The result needs no independence between groups. On the 2,048-item example with both depths **fixed** at 256, 32 groups of 64 give 209.303750 expected hits. A single group gives 256 and singleton groups give 32. [Check the exact calculation](../scripts/group_overlap.py) with `python -S scripts/group_overlap.py`. Stopping depths depend on the data. Use the [measured purchase counts](COVERAGE-RESULTS.md) for early stopping.

## What is new here?

Maximizing sample overlap is an established idea in survey sampling. The [Statistics Canada introduction to sample coordination](https://www150.statcan.gc.ca/n1/pub/12-001-x/2018002/article/54953/01-eng.htm) describes the use of permanent random numbers for repeated selections. [Wu, Nair and Candès](https://arxiv.org/abs/2601.20251) study finite-population model evaluation under a fixed query budget, targeting accuracy intervals with asymptotic coverage.

This study asks a different question. A decision incurs error if it disagrees with the fixed suite, and a release may change which pair is audited next. The contribution is an explicit disclosure rule, a finite bound on any error over that run and a measured bill for each level of coverage. These experiments do not compare accuracy-interval widths or establish priority for sample coordination.

## Limits

Reusing the disclosed word can reproduce the [five-bit counterexample](STRATA.md). A complete query trace calls for a different protocol, such as [restarting at fixed boundaries](RESTART-PROOF.md). The proof assumes ideal random draws. Public seeds support replay on immutable inputs. On scoring failure, charge the attempt and end the run without approving or rerolling. The bound is unconditional for one run. It gives no error rate conditional on approval or completion.
