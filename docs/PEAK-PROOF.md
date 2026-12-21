# How many correctness bits force an entire verdict sequence?

The [drift check](DECISION-RESULTS.md) compares a local release rule with earlier accepted peaks. Here the peaks **determine** the decisions. Fix the offers in order. Model 0 is accepted. On task $t$ with $n_t$ items let $c_{it}$ count model $i$'s correct answers and $d_t=\lfloor 3n_t/100\rfloor$. Accept $i>0$ exactly when

$$
c_{it}\ge c_{jt}-d_t
\quad\text{for every task }t\text{ and every earlier accepted }j.
$$

A certificate reveals individual correctness bits. It must force **every** verdict under **every** completion of the remaining bits. Each model, task and item triple is a distinct bit with no constraints linking it to others. A bit used several times costs one. This is an offline minimum given the complete table. Finding the bits by querying a model can cost more.

## What a certificate must show

Write $a_{it}, b_{it}$ for the revealed correct and incorrect counts. Possible scores range from $a_{it}$ to $n_t-b_{it}$. Put $m_t=n_t-d_t$ and $L_t=n_t+d_t+1$.

* **Pass.** For every earlier accepted $j$ and every $t$, require $a_{it}+b_{jt}\ge m_t$.
* **Block.** For some earlier accepted $j$ and some $t$, require $a_{jt}+b_{it}\ge L_t$.

These tests suffice by induction through the offers. They are also necessary. In a valid certificate the earlier verdicts hold under all completions. A missing pass inequality lets us minimize the challenger and maximize the offending predecessor. If no block witness exists, maximize the challenger on every task and simultaneously minimize every earlier accepted score. The challenger then passes. The extra one in $L_t$ matters because a tie at the tolerance passes.

## Exact minimum

List the accepted models as $j_0=0,j_1,\ldots,j_r$. For one task suppress $t$ and define

$$
\begin{aligned}
A_{j_0}&=0, & B_{j_r}&=0,\\
A_{j_k}&=\min\{m,c_{j_k},\ldots,c_{j_r}\}, &
B_{j_{k-1}}&=m-A_{j_k}\quad (1\le k\le r).
\end{aligned}
$$

Start with $A$ correct and $B$ incorrect bits on each accepted model. This costs **$r\sum_t m_t$**. To this base add the minimum total cost of the following choices.

1. Open any accepted model and task pair $(j,t)$ by revealing its remaining $c_{jt}-A_{jt}$ correct bits once.
2. Assign each blocked $i$ to one open $(j,t)$ with $j<i$ and $c_{jt}\ge c_{it}+d_t+1$. Reveal $L_t-c_{jt}$ incorrect bits of $i$ on $t$.

**Attainability.** Each later accepted score is at least $c_{j_{k-1}}-d$, as is $m$. Thus $B_{j_{k-1}}\le n-c_{j_{k-1}}$. The $A$ values never decrease, so all pass inequalities hold. Every assignment fits the available incorrect bits and supplies a block witness. When $r=0$ the base is zero and only model 0 can witness a block.

**Lower bound.** Take any valid certificate. For $k\ge1$, the pass inequalities against $j_{k-1}$ hold for the entire accepted suffix starting at $j_k$. Since revealed correct counts cannot exceed true scores, $b_{j_{k-1}}\ge m-A_{j_k}$. The adjacent inequality also gives $b_{j_{k-1}}\ge m-a_{j_k}$. Hence

$$
a_{j_k}+b_{j_{k-1}}\ge m+(a_{j_k}-A_{j_k})_+ .
$$

These pairs charge disjoint bits. The initial $a_{j_0}$ is entirely extra. Thus the base and all positive excesses above $A$ are paid for.

Choose one witness per block. Suppose an accepted cell with score $c$ and $a$ revealed correct bits witnesses $h\ge1$ blocks. Its excess plus those blocks' incorrect bits cost at least $(a-A)_+ + h(L-a)$. Subtracting the full opening and assignment cost gives

$$
(a-A)_+ + h(L-a) - \big[c-A+h(L-c)\big]
= (A-a)_+ + (h-1)(c-a)\ge0 .
$$

Unused cells need no opening. Each block was charged once, so summing proves the minimum.

## How to check an optimum without running the search

The [independent checker](../scripts/peak_bound.py) reconstructs the census path and checks that the disclosed counts are available, force the verdicts and add up to the reported bill. A separate proof rules out a cheaper certificate.

At a branch, either buy an undecided cell $(j,t)$ or skip it. Both children must pass. Charge the opening fee $f=c_{jt}-A_{jt}$ immediately on the buy side. A null leaf is valid only if some block has no eligible witness left, even with all undecided cells available.

At a price leaf, assign a nonnegative integer $\pi_i$ to each blocked offer in chronological order. For every cell still available, write $E$ for the blocks it can witness and $w=L_t-c_{jt}$ for its assignment cost. Require

$$
\sum_{i\in E}(\pi_i-w)_+\ \le
\begin{cases}
0 & \text{if already bought},\\
f & \text{if undecided}.
\end{cases}
$$

For any assignment, the prices of the blocks assigned to one cell sum to at most their assignment costs plus its unpaid fee. Summing once per used cell shows that the base, fees already bought and all block prices together give a lower bound. It must reach the reported bill in every surviving branch.

The branches exhaust all opening choices. Even when no single price vector suffices, one can split until every opening is decided. In each feasible leaf, pricing each block at its cheapest bought witness then gives the exact cost for those choices. This guarantees a finite proof, though the tree can be large.

## Three examples with 100 items per task

**Sharing a witness.** The scores **90, 93, 90, 88, 87** give three accepted models followed by two blocks. The pass certificate uses $A=(0,90,90)$ and $B=(7,7,0)$, costing 194. Only the 93 can witness either block. Revealing 92 of its correct bits costs two extra bits and requires 12 incorrect bits per block. Revealing all 93 costs three extra bits and requires only 11 per block. The minimum is **219**.

**A cheaper witness below the peak.** With scores **90, 89, 85**, the second model passes and the third fails. The 97 pass bits already include all 89 correct bits of the second model. Its witness costs only 15 more bits, for a minimum of **112**. Using the peak instead would cost 90 more correct bits plus 14 incorrect ones. A search restricted to record scores can miss the optimum.

**Minimum set cover.** Let a collection of sets cover a universe $U$. Give each set a task and let model 0 score 100 on every task. Each element gets a challenger scoring 96 on tasks whose sets contain it and 100 elsewhere. Every challenger blocks. Opening an initial task costs 100 bits and can witness precisely the elements of its set for four more bits each. Thus if $\tau$ sets suffice and fewer do not, the minimum is $100\tau+4|U|$. With variable task count, exact certificate minimization already contains minimum set cover.

The distinct-bit assumption matters. If a challenger is known to repeat the initial model with identical answers, it passes automatically with zero reveals. Such identity constraints, disclosed scores and statistical error allowances change the question.
