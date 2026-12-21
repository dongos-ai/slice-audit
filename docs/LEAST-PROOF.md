# Disclose one least represented group

After a verdict, report **one group index** from a fixed prefix of the planned order. The [protocol](LEAST.md) swaps two group names before the next comparison. This preserves the one-run error bound and minimizes expected extra purchases for a particular two-prefix problem.

## What stays private

Partition a task of $N=gs+r$ items into $g\ge1$ eligible groups of equal size $s>0$ and, optionally, a residual group of any size $r$. Fix the partition and prefix length $0\le b\le N$ before sampling. The residual participates in the audit but cannot receive the mark. Include zero counts when finding the minimum.

Write a uniform item permutation as a uniform word $W$ of group labels with the required multiplicities and independent uniform item orders within each group. Keep those private item orders for the run. Let $X_j(W)$ count label $j$ in the first $b$ positions and let $L(W)$ be the set of eligible minimizers.

1. Initially choose $J$ uniformly from $L(W)$, using independent randomness.
2. After the verdict report only $J$. Hide the minimum count, ties, label word, actual stopping depth and query trace. The planned prefix may extend beyond the items audited.
3. Draw a fresh private $K$ uniformly from **all** $g$ eligible labels, including $J$. Exchange labels $J$ and $K$ throughout the whole word. Keep the items assigned to their original groups. Read each group’s private order from the beginning. Carry $K$ as the new mark, including on ties, without a second tie draw. Reveal it only after the next verdict.

## The invariant is a distribution on marked words

For the set $\mathcal W$ of legal words, the initial joint law is

$$
\mu(w,j)=\frac{\mathbf 1\{j\in L(w)\}}{|\mathcal W|\,|L(w)|}.
$$

Relabeling eligible groups preserves this law. Thus the mark is uniform among the $g$ labels. Write $\mu_j$ for the conditional word law given mark $j$. The transposition exchanging $j$ and $k$ maps $\mu_j$ exactly to $\mu_k$. In particular a word with several tied groups gets the factor $1/|L(w)|$ in the joint law.

Imagine all offers planned in advance, even those never reached. Suppose the current marked word has law $\mu$ conditional on all **earlier marks**. After the current mark $j$ is released, the word has law $\mu_j$. Given the fresh draw $K=k$, the swapped word has law $\mu_k$. Since each $k$ has probability $1/g$, the next marked word again has law $\mu$ conditional on every mark released so far. This proves the invariant by induction. The new mark is uniform among ties given the new word and earlier marks. It need not be a fresh tie draw given the prior hidden state.

The private item orders remain independent of the words and marks. The next item order is therefore uniform given prior marks. Use independent copies of the construction across tasks. The minimum count itself persists unchanged. If it can vary under a uniform draw, disclosing its value destroys conditional uniformity. To release the [complete label word](COVERAGE-PROOF.md), refresh the word instead.

## Adaptive challengers

Fix the panel, rule and limit of $E$ offers. Fix all controller inputs and random coins jointly independent of the draws. Let the controller adapt to prior marks and verdicts alone. Commit both models before each audit, with fixed answers per item thereafter. Reset the [paired test](DIFFERENCE.md) at $d=40E$ on every offer. A cached answer may replace scoring only when its item is requested. Isolate scorer state, cache hits, costs and timing. End the run on scoring failure without approval or retry.

Feed the controller the same marks and the [correct census verdicts](FEEDBACK.md). Given only marks before offer $i$, this hypothetical path has either ended or selected a fixed pair. By the invariant its sampled test has error probability at most $1/(40E)$ conditional on those marks. A first actual error at $i$ implies that very error on the hypothetical pair. Average each bound and sum over $i$. The chance of any wrong verdict is at most **1/40** per run. Do not condition on earlier sampled verdicts, reaching the offer or the new mark. The result assumes ideal private draws and concerns agreement on this fixed suite.

## A sharp two-offer cost bound

Prespecify two consecutive offers and one common model on this task. Buy both prefixes of length $b$ with an initially empty cache, charging one score per distinct item. Average over planned orders without selecting surviving paths or conditioning on decisions. Compare designs that report a true minimizer $J$ after every offer. Require a uniform initial order and a uniform order at each later offer conditional on all earlier marks.

Write $M=\min_j X_j(W)$ over eligible groups and $X'_j$ for counts in the next prefix. The old cache contains only $M$ items in group $J$. The number $D$ of new purchases therefore satisfies

$$
D\ge (X'_J-M)_+\ge X'_J-M,\qquad
\mathbb E D\ge \frac{bs}{N}-\mathbb E M.
$$

The conditional uniformity gives $\mathbb E[X'_J\mid\text{marks through }J]=bs/N$. Under the swap, group $J$ grows from $M$ to $X_K$, group $K$ shrinks to $M$, and all other counts stay unchanged. Because group prefixes are nested, **exactly** $X_K-M$ items are new, including zero when $K=J$. This attains the bound at every prespecified adjacent pair. The mean minimum can be computed by summing its tail probabilities,

$$
\mathbb E M=\sum_{u=1}^{\min(s,\lfloor b/g\rfloor)}
\frac{[z^b](1+z)^r\left(\sum_{x=u}^{s}\binom{s}{x}z^x\right)^g}{\binom{N}{b}}.
$$

Each coefficient counts subsets with at least $u$ items in every eligible group. The optimum concerns those two prefixes only. Earlier purchases, intervening offers, data-dependent stopping and actual release paths can change the bill.

## Relation to sample coordination

[Schiopu-Kratina et al.](https://doi.org/10.1016/j.jspi.2014.02.002) optimize overlap for surveys whose strata can change between waves. Here the partition is fixed. A controller observes a particular statistic from the earlier order. We require the next *entire permutation* to remain uniform conditional on previously disclosed statistics. We claim a solution to this specified problem, without claiming priority for sample coordination.

Sequential evaluation is also established. For example, [Arviv et al.](https://arxiv.org/abs/2607.08522) investigate stopping criteria for several model evaluation objectives. [Bielakova](https://arxiv.org/abs/2612.17256) studies allocating generations per task. Here fixed item responses can be cached. There is no sampling over future generations.

## Four items show why ties matter

Use two groups $A,B$ of two items each and $b=2$. Both items come from $A$ with probability $1/6$, both from $B$ with probability $1/6$, and one from each with probability $2/3$. Thus $\mathbb E M=2/3$ and the minimum expected extra cost is $1-2/3=1/3$. The swap buys two new items precisely when the prefix is homogeneous and the fresh mark changes, an event of probability $1/6$.

If ties always favor $A$, a report of $B$ implies the prefix was $AA$. Swapping names can now produce only $AA$ or $BB$. A uniform next order would allow a mixed prefix with probability $2/3$. Deterministic tie breaking can therefore invalidate this transition.

Random tie breaking alone also fails if the entire order is reused. In the [five-bit construction](STRATA.md), condition on all group counts and the independent tie draw. The chosen group still has the minimum count, with uniformly sampled members and positions. The same false-clearance lower bound of **2.7248%** holds.
