# A better way to reuse answers when the minimum can move

[Fixed-minimum theorem](ANCHOR-PROOF.md) · [Integer bound](../scripts/anchor_integer.py) · [Construction](../scripts/anchor_menu.py) · [Prices and replay](ANCHOR-RESULTS.md)

The original-plan exchange is optimal for every fixed horizon if all prefixes have the same minimum eligible count. The six-item example shows that relaxing this condition matters. Does it still matter with **32 groups and 2,048 items**? This note gives a finite construction and a computable lower bound for that larger case. These are exploratory extensions of the theory. They use no checkpoint answers.

One model starts with no paid items. It is sampled for $T$ predetermined prefixes of length $b$, with no other purchases and fixed group membership. Its cost is the number of distinct items ever requested. Each order must be uniform conditional on previous reports. Each report names a least represented eligible group, uniform among ties conditional on the current group word and earlier reports. There is no requirement that the minimum count stay fixed. In both arguments the analyst sees the reports but cannot see the private samples or their costs. We do not condition on the model having survived an audit.

## One lower bound per possible final sample

In the last prefix let the $g$ eligible group counts be $x_i$. A residual group can contribute to the bill but cannot be reported. Let $H$ be the largest final count of any group reported before the last prefix. Take $T\ge2$. Write $D$ for the number of distinct items beyond $b$ and $L$ for the smallest eligible group size in the union.

- At any earlier report, the marked group had count at most $L$ because it was then a minimum. Compare that prefix with the last prefix. At least $H-L$ additional items are necessary for one of these comparisons.
- Every eligible group now needs at least $L$ items in the union. Starting from the final prefix, at least $\sum_i(L-x_i)_+$ new items are necessary.

Consequently $D$ is at least the **smallest integer** $d\ge0$ satisfying

$$
\sum_i (H-d-x_i)_+\le d.
$$

This is the integer version of the ordered lower bounds, optimized separately for every outcome before averaging. The [earliest different report](ANCHOR-PROOF.md#an-unrestricted-lower-bound) still gives a useful second bound at short horizons.

### Computing the expectation without listing the samples

Set $A_l=\sum_i(l-x_i)_+$ and $T_l=l+A_l$. As $l$ increases from zero, $T_l$ increases strictly. The bound at $H$ is $H-\max\{l:T_l\le H\}$. As $H$ rises from $h-1$ to $h$ it rises by one, except when $h=T_l$ for some $l\ge1$.

The final counts are those of a uniform subset, independent of prior marks. If $m$ counts reach $h$, the chance $H$ reaches $h$ is $1-(1-m/g)^{T-1}$. Count these subsets and exclude those with $A_l=h-l$. For any specified set of $i$ high labels, choose other labels below $l$ and use the deficit $h-l$ to count their contributions exactly. Standard binomial coefficients count the remaining choices of at least $l$ or at least $h$ items per group. Binomial inversion recovers the count with exactly $m$ high labels. The [code](../scripts/anchor_integer.py) performs this arithmetic on integers before averaging. This counts a necessary condition. A coupling attaining that cost on every outcome need not exist.

## A menu of samples with two different minima

Now assume $g\ge3$, each group has size $s$ and there is no residual group. Consider a sorted count vector $x=(m,x_2,\ldots,x_{g-1},h)$ of total $b$ with a unique minimum, a unique maximum and $h-m\ge3$. Let $y$ transfer one unit from the maximum to the minimum. It may have ties. Each row in the following table is a possible prefix for the same model. In this example $x=(1,2,3,4)$ and $y=(2,2,3,3)$.

| Report | A | B | C | D | Sorted counts |
|---|---:|---:|---:|---:|---|
| A | **1** | 2 | 3 | 4 | 1 2 3 4 |
| B | 2 | **1** | 3 | 4 | 1 2 3 4 |
| C | 3 | 2 | **1** | 4 | 1 2 3 4 |
| D | 3 | 2 | 3 | **2** | 2 2 3 3 |
| Union | 3 | 2 | 3 | 4 | 12 items |

For each possible report except the last, swap its count with the first count in $x$. For the last, place $h-1$ first, $m+1$ last and keep the middle as it was. All marks are minimizers. The largest demand per coordinate is $(h-1,x_2,\ldots,x_{g-1},h)$. With a fixed private queue in each group these require at most $b+h-m-1$ purchases, with equality once all marks occur.

Privately permute the group names uniformly **once** for this menu. Independently draw each mark uniformly with replacement and use its row. Fill the prefix and suffix uniformly conditional on its counts, using the private item queues. The output remains exchangeable given previous marks because the marks are independent of the permutation, menu and queues. Conditional on a sorted profile, every labeling is equally likely, and conditional on the labeled counts, every minimizing label is equally likely as the mark. This includes the tie in the last row. It remains to restore the correct probability of each profile.

## Paying for the menu out of the original probabilities

Let $P_x$ be the probability of a sorted profile in a uniform subset. Assign the menu of $x$ probability

$$
w_x=\min(P_x,\ gP_y).
$$

The menu consumes $(g-1)w_x/g$ of the probability of $x$ and $w_x/g$ of that of $y$. Any remaining probability of a profile runs the original-plan exchange with that profile. The latter first permutes the counts uniformly and marks a uniform minimizer. Each subsequent mark is independent and uniform. Permuting from that saved mark to the new one restores the same conditional law for that profile. The menu choice stays hidden at all times.

**No profile is overspent.** A target profile $y$ has at most one predecessor. Lower one of its smallest entries and raise one of its largest. Ties do not change the sorted answer. If the target cannot itself start a menu, the cap $gP_y$ suffices. If it can, its extremes are unique. In that case

$$
\frac{P_y}{P_x}=\frac{(s-m)h}{(m+1)(s-h+1)}>1.
$$

So the incoming charge uses at most $P_y/g$ and the outgoing one uses at most $(g-1)P_y/g$. The same argument permits using only a subset of the menus. Thus this is a valid probability law with the desired marked order at every horizon.

The ratio comes from the binomial weights $\prod_i\binom{s}{x_i}$ multiplied by the number of distinct labelings. When $i$ interior counts equal $m+1$ and $j$ equal $h-1$, divide the ratio above by $(i+1)(j+1)$ for the possible ties in $y$. The [calculator](../scripts/anchor_menu.py) sums by $m,h$ and these two multiplicities, extracting coefficients of powers of a binomial polynomial for the interior counts. It can price the construction without enumerating every profile.

## What does this buy?

Given the same two profiles and their probabilities inside the menu, the original-plan exchange costs an extra $h-m-2/g$ at the limit. The menu costs $h-m-1$. Its saving is exactly $1-2/g$ **per menu**, to be multiplied by the total assigned probability. The smaller minimum survives on all but one of the menu rows. The larger minimum on that last row is exactly what allows the improvement. This gives a strict gain whenever any eligible profile has positive mass.

There is a finite-horizon certificate too. Let $F_t(v)$ be the expected maximum of $t$ independent uniform coordinate draws from $v$. Put $z=(m,x_2,\ldots,x_{g-1},h-1)$. The first coordinate of the menu sees these counts in some order. Each other coordinate reaches its cap unless it is the only mark ever drawn. For $T\ge2$ the expected extra cost is therefore

$$
F_T(z)-m-(b-gm-1)g^{-T}.
$$

For the original-plan exchange, the extra cost at profile $v$ is $F_{T-1}(v)-\min v$. Raising the last entry of $z$ to obtain $x$ adds $1-(1-1/g)^{T-1}$ to that maximum. Raising its first entry to obtain $y$ adds $g^{1-T}$. The weighted saving from using the menu instead of the two corresponding pieces of the original-plan law, per unit of menu probability, is

$$
1-2/g-(1-1/g)^T+(b-gm)g^{-T}-[F_T(z)-F_{T-1}(z)] .
$$

The bracket is at most $(h-m-1)\max_{1\le i<g}(i/g)^{T-1}(1-i/g)$. Sum the probability of reaching each new integer level for the first time at draw $T$. Here $i$ is the number of entries below that level. For a fixed horizon, use only those menus for which the resulting certified saving is positive. This selection depends only on the population, prefix size and horizon. The resulting number is an upper bound on achievable cost. The optimum over all policies can be lower.

Run these commands from the repository for the exact rational calculations.

~~~sh
python -S scripts/anchor_integer.py --exact
python -S scripts/anchor_menu.py --exact
~~~

## Sampling the construction directly

The [research sampler](../scripts/anchor_draw.py) draws a full order on every use. It needs no list of all count profiles. Start by drawing a uniform subset, keeping only the sorted group counts $x$. Let $n_x$ denote the number of subsets with that profile, so $P_x=n_x/\binom{gs}b$. Draw one integer ticket uniformly out of $g n_x$.

- If $x$ funds its own menu, give it $(g-1)\min(n_x, g n_y)$ tickets.
- If $x$ is the target of the menu of $v$, give that menu $\min(n_v,g n_x)$ tickets.
- Any leftover tickets keep the original plan at profile $x$.

The two contributions to any menu add to exactly its required mass. The ticket source is discarded. Keep a private relabeling and a private queue per physical group across all uses. For a menu, choose the current mark independently, shuffle positions uniformly within the prefix and suffix at the chosen counts and fill from the beginning of each queue. The original-plan branch retains its first complete word instead. A fixed number of turns uses the finite-horizon selection criterion above. The limit mode uses every eligible menu.

~~~sh
python -S scripts/anchor_draw.py --small --turns 5 --seed 7
python -S scripts/anchor_draw.py --turns 128 --seed 7
python -S scripts/anchor_draw.py --limit --turns 8
~~~

The [small tests](../tests/test_anchor_draw.py) enumerate the marked laws. A seeded run only illustrates a possible draw. The output discloses the private branch, counts and purchases for inspection. Never expose these fields to a model selector under the one-name guarantee.

The actual release API and the checkpoint replay use the simpler original or successive exchanges. The menu sampler is for a fixed-depth experiment with one model. Its expectation says nothing about wall time or the bill under adaptive stops. The unrestricted optimization problem at this scale remains open.
