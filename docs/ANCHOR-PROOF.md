# A recurring model needs a plan for more than two comparisons

[Try four prefixes](../least.html#repeat) · [Design](ANCHOR.md) · [Results](ANCHOR-RESULTS.md) · [Exact prices](../scripts/anchor_price.py) · [Counterexample](../scripts/anchor_exception.py) · [API](../src/least.py)

Consider a reference that keeps surviving challenges. After each offer an evaluation service names one group least represented in a planned sample. Repeating the exact same sample would allow a model chooser to target that group. [Exchanging the old and new reported labels](LEAST-PROOF.md) minimizes the additional bill for a pair of equal samples. For four or more samples the best reuse of an *entire cache* can be different.

## Four offers by hand

Take three groups $A,B,C$ of two items each. Buy a prefix of four for the same model every time. Always take the first items in the group's fixed private order. The initial counts are $(1,2,1)$. On a tie let the initial mark be $A$. For subsequent marks $B,C,A$, compare two ways to provide the promised reports.

| Mark | Exchange on the previous plan | Paid so far | Exchange on the original plan | Paid so far |
|---|---|---:|---|---:|
| A | 1 2 1 | 4 | 1 2 1 | 4 |
| B | 2 1 1 | 5 | 2 1 1 | 5 |
| C | 2 1 1 | 5 | 1 2 1 | 5 |
| A | 1 1 2 | **6** | 1 2 1 | **5** |

The extra item is the second item of C. On the third comparison, swapping two groups of size one leaves their counts unchanged. The mark still moves. That matters for the fourth comparison.

## Why the release test still works

Use the notation and [private state requirements](LEAST-PROOF.md) of the two-prefix result. Fix $g$ eligible groups of $s$ items each and a residual group of $r$ items that cannot be reported. Let $N=gs+r$. A word $W$ assigns group labels to all positions. $X_j(W)$ counts label $j$ in its first $b$ positions. A mark $J$ is a uniformly chosen minimizing eligible group. Retain private, independent, uniform item queues inside the groups. A label exchange moves **slots**. Items keep their group membership and within-group ranks.

Draw the initial marked word as before. Save this pair as the initial reference plan. On each later offer draw a fresh mark $K$ uniformly among all eligible names. Exchange $K$ with the **saved** mark on the **saved** word and use $K$ as the new mark. After a promotion save the promoted model's just-used word and mark as the next reference plan. A rejection leaves the saved pair intact. Save the entire plan even when scoring stopped early.

For the proof, fix the controller's coins and inputs independent of sampling. Feed it the reported marks and the verdicts a census would give. On this hypothetical path use the fixed answer for every requested item, even if the real scorer would have failed to return it. Continue past such failures up to the controller's planned stopping rule. This matters because a scorer that fails on particular IDs can make the surviving plans unrepresentative.

Write $\mu_j$ for the initial word law conditional on mark $j$. Relabeling $j$ and $k$ carries $\mu_j$ to $\mu_k$, including the reciprocal tie multiplicity. Given the mark history, every promotion on the hypothetical path is determined. The saved mark is known and the saved word has law $\mu_j$. When a new mark $k$ is drawn, the new word has law $\mu_k$. The rule deciding whether to save it depends only on the marks and the hypothetical verdict path. It sees no other feature of the plan. Thus either choice preserves the saved conditional law. Apply this argument jointly across independent tasks, even when the promotion uses all of them.

Mixing over the newest marks restores uniformity before each offer, conditional on earlier marks on that path. With $E$ planned offers, the paired test starts afresh at denominator $40E$. Its chance of disagreeing with the census on each hypothetical pair is at most $1/(40E)$ given earlier marks. Use the same private draws in the real audit and terminate on any scoring failure without approval or retry. A first wrong verdict at offer $i$ then implies the sampled test on the hypothetical pair at $i$ would also be wrong. Summing over offers bounds the chance of any wrong verdict by $1/40$ per run. The argument never conditions on surviving failures or earlier tests being correct. It relies on hidden timing, queries, cache state and counts, fixed answers and fresh private draws. A count or a stopping depth would be extra feedback.

## A lower bound attained at every fixed horizon

Prespecify $T\ge2$ prefixes of length $b$ for **one model**, initially uncached. No other purchases. Charge one per distinct item. Do not select a model by how long it survived. The following comparison class requires

- a uniform order given earlier marks,
- a uniform minimizing mark given the current word and earlier marks,
- a common minimum count $M$ across the **first $T-1$ prefixes** on each sample path.

The first two conditions imply that the marks are independent uniform labels. The [design](ANCHOR.md) required all $T$ minima to agree. The proof allows the final minimum to change. For $T=2$ only the first prefix defines $M$, so this recovers the unrestricted two-prefix result.

Let $D$ be the union size minus $b$ and $S$ the set of distinct marks among the first $T-1$ prefixes. For each $j\in S$ there was an earlier prefix containing just $M$ items from group $j$. At most $M$ of the final prefix's $X_j(W_T)$ items from that group could have been among the $b$ items in that earlier prefix. Therefore

$$
D\ \ge\ \max_{j\in S} X_j(W_T)-M .
$$

The expectation of the right side is fixed. The final order is uniform given $S$, the law of $S$ is fixed, and the expectation of $M$ is that of a uniform first prefix. Neither the final minimum nor independence between the maximum and $M$ is needed.

**Attainment.** Keep the original order and mark $J_1$ as the anchor throughout this model's appearances. Only the queue for $J_1$ can grow past its initial count. Its greatest length is $\max_{2\le t\le T} X_{J_t}(W_1)$. All other queues either keep their original lengths or shrink to $M$. In the final word, the position of $J_1$ carries the original count of $J_T$. Every other earlier mark retains its original count except possibly $J_T$, whose count is already represented at $J_1$. This proves equality in the displayed inequality, including repeated marks and ties. No knowledge of $T$ is necessary.

## Computing the bill without sampling

Let $U_i$ be the sum, over all subsets of size $b$, of the minimum count among $i$ specified eligible groups. For $P_k(z)=\sum_{j=k}^s \binom{s}{j}z^j$,

$$
U_i=\sum_{k=1}^s [z^b] P_k(z)^i(1+z)^{N-is}.
$$

The factor outside those $i$ groups includes every residual item. Inclusion-exclusion gives the corresponding sum of the maximum over $d$ distinct labels as $\sum_{i=1}^d(-1)^{i+1}\binom di U_i$. The number of sequences of $n$ redraws with exactly $d$ distinct labels satisfies $C_{0,0}=1$ and

$$
C_{n+1,d}=dC_{n,d}+(g-d+1)C_{n,d-1}.
$$

Weight each maximum by $C_{T-1,d}/g^{T-1}$, subtract $U_g$ and divide by $\binom Nb$. This counts only the **additional** purchases. At infinite horizon replace the random $d$ by $g$.

### What if we always exchange on the previous plan?

An additional comparison derived after the design was recorded. Fix a count threshold $k$. Suppose $m$ of the eligible labels reach $k$ in the initial prefix. For $0<m<g$, the mark is always below this threshold. Among labels that have **never** reached it, write $a_t$ for the expected number currently marked and $c_t$ for the expected number unmarked. Start at $(1,g-m-1)$.

Each of those labels becomes the next mark with probability $1/g$. A previously marked label can stay below threshold and become unmarked if it receives a different low count. All other previously unmarked labels keep their counts unless chosen. Thus

$$
a_{t+1}=(a_t+c_t)/g,\qquad
c_{t+1}=\{(g-m-1)a_t+(g-1)c_t\}/g .
$$

The extra expected number of distinct items at level $k$ is $g-m-a_T-c_T$. It tends to $g-m$ because each unvisited label has at least $m/g^2$ probability of reaching that level within two steps. For $m=0$ or $m=g$ there is no gain at that level. Summing over levels counts the extra items exactly. Across all size-$b$ subsets and thresholds, the number with exactly $m$ groups reaching the threshold is $\sum_{i=m}^g(-1)^{i-m}\binom im\binom gi U_i$ for $m>0$.

With the original plan the corresponding extra count for $0<m<g$ is $1-(1-m/g)^{T-1}$. Set $h=g-m-1$ and $p=m/g$. Since $c_1=ha_1$ and $c_{t+1}-ha_{t+1}=p c_t$, we have $a_{t+1}\ge(1-p)a_t$. Thus the preceding-plan increment $p a_t$ is at least the original-plan increment $p(1-p)^{t-1}$. The curves agree for two and three prefixes. At four the preceding-plan exchange costs an additional $m^2(g-m-1)/g^3$ at this level. The six-item example has a strict gap even after averaging over the orders and marks.

## An unrestricted lower bound

This argument needs the two uniformity conditions but allows the minimum to change. For $g\ge2$, let $\mu=bs/N$ and $m_0=\mathbb E M_1$. Compare the first prefix with the **first** later prefix before $T$ whose reported label differs from $J_1$. If there is none, compare with the last prefix. The probability of reaching this fallback is $p=g^{-(T-2)}$.

For the first different mark the original label has mean count $(g\mu-m_0)/(g-1)$. Indeed the eligible total has the same expectation given any mark by symmetry. The marked label carries the minimum, with the other labels exchangeable. This reasoning applies at each possible stopping position because the conditional marked law is fixed given the preceding marks. At the fallback the original label has mean $\mu$. Subtract the original minimum in expectation, once, without conditioning it on the stopping position. Therefore

$$
\mathbb E D\ge \frac{g-p}{g-1}(\mu-m_0).
$$

For two eligible groups this proves optimality of the original-plan exchange even when the minimum can vary. The redraws use just one distinct label with probability $p$, otherwise both. The expected maximum of the two counts is $2\mu-m_0$. At $T=2$ the bound reduces to the two-prefix price for every $g$.

### Using every group count in the last sample

There is a second bound that can be sharper for many offers. Write $U_i$ for the union size within group $i$, $L=\min_{i\le g} U_i$, $x_i=X_i(W_T)$ and $H=\max_{j\in S}x_j$. Count residual purchases in $D$ as usual. When an earlier mark $j$ appeared, its count was at most $L$. Indeed it was minimal and every group's count was bounded by its own union. That prefix can be compared with the final one to give $D\ge H-L$.

For $1\le k\le g$, take the $k$ eligible groups with smallest final counts, whose total is $B_k$. Their union sizes add to at least $kL$, but increasing those final counts to the union sizes costs at most $D$ in total. Therefore

$$
(k+1)D\ \ge\ kH-B_k .
$$

Use any fixed $k$ and take expectations. The first-order exchange result gives $\mathbb E H$ as the anchored extra cost plus $m_0$. At a level reached by $m$ of $g$ groups, exactly $(m-g+k)_+$ of the $k$ smallest contribute one unit to $B_k$. Thus the [integer coefficient calculation](../scripts/anchor_floor.py) can reuse the threshold counts above. Maximize the resulting **lower bounds** over $k$ and the previous argument. The gap to the original-plan price is one way to bound the value of relaxing the common-minimum restriction. Neither comparison requires the current mark to be independent of the hidden past.

A tighter calculation can select $k$ by the rank of $H$ in the final eligible counts. Sort those counts in ascending order with equal values ordered by group index. Conditional on the final word, the earlier marks are still independent and uniform. The largest rank $R$ among them is independent of the final word, with

$$
\Pr(R=i)=\{i^{T-1}-(i-1)^{T-1}\}/g^{T-1}.
$$

Given $R=i$, the expected value of $H$ is $\mathbb E B_i-\mathbb E B_{i-1}$ with $B_0=0$. Maximize over $k$ separately for each such rank, then average those lower bounds. This argument relies on the **conditional** uniformity of the final word given prior reports. Mere marginal uniformity would not suffice.

## Letting the minimum vary can change the optimum

The common minimum is a substantive restriction. Take three prefixes in the six-item example. Exchanging on the original plan has expected cost $24/5$. There is a different admissible joint distribution with expected cost **$212/45$**. Here is a proof of the unrestricted minimum under the two uniformity requirements.

Write $A=J_1$. Take $L=2$ if $J_2\ne A$ and $L=3$ otherwise. The union pays at least $4+X_A(W_L)-M_1$ by comparison with the first prefix. A specified group in a uniform four-item subset has mean $4/3$. The minimum has mean $4/5$. Conditional on another group being marked, symmetry gives the specified group mean $(4-4/5)/2=8/5$. Thus the expected extra cost is at least

$$
\frac23\frac85+\frac13\frac43-\frac45=\frac{32}{45}.
$$

For attainment, choose the first two marks independently and uniformly. If they coincide, use the original-plan exchange conditional on that coincidence. Otherwise rename them $A,B$ and the remaining group $C$. In the table, **AB** means omit one item each of groups A and B, and **AA** means omit both of group A. Draw one row with the stated multiplicity out of 15.

| First | Second | Third | Multiplicity |
|---|---|---|---:|
| AA | AB | AA | 1 |
| AA | AB | AC | 2 |
| AB | AB | AB | 3 |
| AB | BB | BB | 1 |
| AB | BB | AB | 1 |
| AB | BB | BC | 1 |
| AC | BC | AC | 2 |
| AC | BC | BC | 3 |
| AC | BC | CC | 1 |

The first column has weights 3, 6, 6 on AA, AB, AC, exactly the law given the first mark. The second has the analogous conditional law for B. In the third column each double omission occurs once and each mixed omission four times. That is a uniform subset's count law. Mark its minimum with a uniform tie break. Use uniform group words conditional on the counts, fill each suffix uniformly and draw one private item order per group, independent of the plans and other groups. Reuse that order from its beginning on every offer. The marks may be privately planned in advance. Reveal each only after its offer. These rules preserve the two required conditional laws. They do not keep the minimum constant or require independence from the hidden past.

The equal-mark branch pays $8/15$ extra in expectation. The distinct branch pays $12/15$. Their weighted average matches the lower bound. The first row of the table shows exactly where the fixed-minimum theorem stops applying. The minimum changes from zero to one **between the first two prefixes**. The [finite checker](../scripts/anchor_exception.py) enumerates the conditional distributions. This construction is separate from the policy used in the checkpoint replay.

## The long-run optimum without a fixed minimum

There is a useful way to turn an arbitrarily long design problem into a finite one. Let $\nu_j$ be the distribution of the **whole vector of counts** in a uniform prefix given mark $j$, including any residual count. It incorporates randomized tie breaking. For each eligible label take one vector $Y^j$ with marginal law $\nu_j$. Choose their joint distribution freely. Denote by $C$ the smallest possible value of

$$
\mathbb E\sum_i\max_{1\le j\le g}Y^j_i .
$$

The sum includes the residual. The vector spaces are finite, so a minimum exists. If $C_T$ is the smallest expected number of distinct items for $T$ prefixes, then

$$
C-gb(1-1/g)^T \le C_T \le C .
$$

**Upper bound.** Privately draw a minimizing tuple. At each comparison choose a fresh uniform mark $j$ and use its vector. Sample a uniform word with those prefix counts and fill it from fixed independent queues. Conditional on earlier marks, the tuple retains its original law. The current marked word has the required distribution. Every group uses at most the largest count in its coordinate.

**Lower bound.** From any admissible $T$-prefix design take the counts the first time each mark occurs. For each $j$, conditional on a particular preceding mark history with no earlier $j$ and on reporting $j$ now, the count vector has law $\nu_j$. Fill in missing marks with independent draws from their respective laws. The resulting tuple has the required marginals. Avoid conditioning on **all** marks being seen. That future event could bias earlier words. For observed marks the sum of coordinate maxima is bounded by the items actually bought. Each absent label adds at most $b$. Its absence probability is $(1-1/g)^T$, proving the claim.

**An example that works with fresh marks forever.** Again take three groups of two, buying four items per step. Privately choose a persistent uniform group $H$. Choose a second hidden label $R$ once. Set $R=H$ with probability $3/5$, otherwise choose it uniformly among the other two. Each time draw a new independent uniform mark $J$.

- If $J\ne H$, omit one item from each of $J,H$.
- If $J=H$, omit one item each of $H,R$, taking both items of $H$ when the labels coincide.

Given the mark, the probability of omitting both its items is $1/5$ and the probability of each mixed omission involving it is $2/5$, exactly as required. As before, keep private queues and uniformly fill the word given the counts. The last item of $H$ is never used. The bill is at most five. A bill of only four would require identical sampled sets. No single four-item set can have every one of the three labels at the minimum because four is not divisible by three. All three marks eventually appear with probability one. Thus $C=5$, below the original-plan limit of $26/5$.

The [finite examples](../scripts/anchor_exception.py) show why the unrestricted and fixed-minimum questions have different answers. The coupling argument characterizes the unrestricted limit. It does not solve the 32-group case exactly. A [separate construction](ANCHOR-MENU.md) beats the original-plan exchange even on that case. It also improves the lower bound by optimizing and rounding for each possible final sample.

## What changes with adaptive stops?

For each model and task, the union of actually requested prefixes is at least the largest requested depth. Summing these maxima gives a lower bound on paid answers **at those observed depths**. Subtracting that sum from the bill gives the exact number of extra purchases due to lack of nesting. Both terms can change when a different order changes a verdict, a later reference or a stopping time. In particular the least represented group at depth 256 may have many items at another depth. The fixed-depth optimum does not imply that changing the saved plan will lower the measured bill. See the [full comparison](ANCHOR-RESULTS.md).
