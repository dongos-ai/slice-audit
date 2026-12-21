# When can two checkpoint audits share a question order?

[Experiment design](CHAINS.md) · [Paired audit](../src/difference.py) · [Two-model cache](../src/chain.py) · [Exact tests](../tests/test_difference_exact.py)

**Fix the whole trajectory before sampling.** On that condition one random order per task can serve every adjacent comparison. This lets the middle model answer a question once for both neighbors. If the next model can change in response to earlier queries, the same scheme can falsely clear it with probability one. A construction appears below.

A [separate extension](FEEDBACK.md) permits decisions to influence the next comparison when the controller sees only prior binary verdicts. A carefully constructed seven-bit disclosure already invalidates the original bound. The extension requires the scorer, timing, cache state and query transcript to remain isolated from the controller.

## What one comparison measures

For a task with $N$ labeled items, let $D_i$ be the previous model's correctness bit minus the candidate's. A loss contributes $+1$, a recovery $-1$ and unchanged correctness zero. Block if

$$
\sum_i D_i\ge k,\qquad k=\lfloor 3N/100\rfloor+1.
$$

A three-point drop is allowed. A recovery can cancel a lost answer. Two wrong answers contribute zero even when the selected options differ. The decision gives neither an accuracy estimate nor a guarantee of retaining specific correct answers.

Write $E$ for the number of planned comparisons and $G$ for the initial number of tasks in one comparison. Both models must return fixed answers for each question, independent of order and batch composition. Draw a uniform permutation without replacement for each task, independently across tasks. Within a comparison, query both models on the next 64 items of each active task or its entire remainder if shorter. Pay for the full round. Retire cleared tasks and end the comparison on any block.

## Two one-sided tests

Each test uses signed observations $X_i=sD_i$ and a null hypothesis $\sum_i X_i\ge B$.

| Action when the null is rejected | Sign $s$ | Boundary $B$ | Wealth threshold |
| --- | ---: | ---: | ---: |
| Clear the task | $+1$ | $k$ | $dS$ |
| Block the comparison | $-1$ | $1-k$ | $dGS$ |

Here $S=2^{40}$ is the initial wealth of each test and $d=40E$. The second boundary follows from the integer passing condition $\sum_iD_i\le k-1$. Retiring tasks leaves the original $G$ unchanged.

After $t$ observations let $m$ be their signed sum and $h$ the count of nonzero differences. At the **start of each batch**, choose a stake separately for each side using

$$
u=\frac{B-m}{N-t},\qquad v=\frac{m}{t+32},\qquad
q=\frac{h+4}{t+32}-v^2,\qquad
a=\operatorname{clip}_{[0,230]}\left(\left\lfloor
\frac{256(u-v)(1-u)}{q+(u-v)^2}\right\rfloor\right).
$$

Since $m^2\le h^2\le ht$, the numerator $(h+4)(t+32)-m^2$ of $q$ is positive. The code clears denominators before integer division. The constants affect stopping cost. Validity uses only that the stake is selected from the past and stays in range.

Keep $a$ fixed for the batch. **Before each draw**, refresh $R=N-t$ and $L=B-m$. For $-R\le L<R$ and next signed observation $x$, set

$$
W'=\left\lfloor W\left(1+\frac{a(L-Rx)}{256(R-L)}\right)\right\rfloor .
$$

Skip the bet at $L=R$, where the null requires all remaining observations to equal one. At $L<-R$ the null already holds for every completion. At $L>R$ the null is impossible. In these three regions no subsequent draw can restore a usable bet. For example, $R-L$ decreases by $1-x\ge0$ at each draw.

At batch end let $M$ be the raw sum of observed $D_i$ and $R$ the unseen count. Block if $M-R\ge k$, clear if $M+R<k$. These deterministic bounds take priority and always resolve a census. Otherwise check the blocking threshold first and then the clearing threshold, including equality.

## Why stopping and reuse preserve the bound

Consider one task on one edge, run in isolation to resolution. Under its null, the uniform remaining order gives

$$
\mathbb E[X_{t+1}\mid X_1,\ldots,X_t]
=\frac{\sum_i X_i-m}{R}\ge \frac LR.
$$

On a betting step the factor is smallest at $x=1$, where it is $1-a/256>0$. Substituting the conditional mean above gives expected factor at most one. Rounding each product down preserves the inequality. Thus wealth is a nonnegative supermartingale under the null. Hold it constant on skipped steps and after stopping. Stop at the first batch end reaching $cS$ or the census, whichever comes first. Repeated conditional expectation over this finite horizon gives expected stopped wealth at most $S$, hence crossing probability at most $1/c$.

An actual task decision lies on that isolated path. Other tasks can end the comparison before it is reached. For a failing comparison, fix one truly failing task. A false clearance requires that task to clear, with probability at most $1/d$. For a passing comparison, any task can cause a false block. The sum of the $G$ bounds is $G/(dG)=1/d$.

Now fix **all** model answers, tasks, edges and rules. Each edge receives exactly the required marginal permutation law whether orders are fresh or shared. Its cache may answer requested IDs but cannot affect the next request or stake. Apply the argument above to each edge **without conditioning on earlier edges' transcripts**. Each fixed edge has just one possible direction of error. A union bound gives

$$
\Pr(\text{any wrong decision in the trajectory})\le E/d=1/40 .
$$

No independence across edges is needed. Fixing the path in advance is sufficient. The [first-error proof](FEEDBACK.md) also permits selection from previous binary decisions alone. A [fresh permutation after a disclosure](RESTART-PROOF.md) lets the next group condition on the completed transcript. This budget covers one run of one design on one fixed trajectory. The probability is over random orders. Published seeds reproduce particular draws and cannot protect an audit if the model can adapt to them. Repetitions, choosing between designs after seeing their results and multiple trajectories need their own accounting. Agreement between two randomized runs cannot establish correctness. The recorded census supplies the truth.

## A model chosen after the first audit can always pass

Take two edges, one task, $N=2048$, $k=62$ and $d=80$. The first two models answer every question correctly. **The first edge clears after 256 draws for every order.**

All differences are zero. The blocking stake stays zero and the count bounds remain unresolved. For clearance $h=m=0$ throughout, so each draw replaces $W$ by $\lfloor W(1+62a/[256(R-62)])\rfloor$. Starting at $S$ gives the following exact path.

| Draws completed | Stake in that batch | Integer wealth |
| ---: | ---: | ---: |
| 64 | 59 | 1,752,599,290,845 |
| 128 | 181 | 7,601,094,079,480 |
| 192 | 230 | 51,994,222,560,527 |
| 256 | 230 | 380,975,253,248,825 |

The last value crosses $80S=87{,}960{,}930{,}222{,}080$. Now choose model three to fail exactly 62 **unqueried** items and match model two elsewhere. The same order reproduces the entire first transcript up to its clearing time. The second edge clears even though its census blocks. Knowing the first set of queried IDs suffices.

If model selection depends on the sampled identities, freeze the new model and draw a fresh independent order after selection. Then the probability of missing all 62 errors through draw 256 is $\binom{1792}{62}/\binom{2048}{62}\approx0.02218\%$. That particular path gives a lower bound on the total false-clear probability.

## The price of a shared prefix

For one task let $d_e$ count paid paired questions at edge $e$, including the final round. Set $d_0=d_{E+1}=0$. A middle model sees two nested prefixes, so the number of distinct model–question evaluations over all checkpoints is

$$
C=\sum_{j=0}^{E}\max(d_j,d_{j+1})
=\sum_{e=1}^E d_e+\frac12\sum_{j=0}^E|d_{j+1}-d_j|.
$$

Sum over tasks. Without caching the cost is $2\sum_e d_e$ per task. With fresh orders count the actual union of requested IDs on each model. Conditioning on the observed stopping depths can bias the subsets, so multiplying the depths and dividing by $N$ need not give the expected overlap. These counts omit model loading, latency and memory costs.

The [cost calculation](../scripts/chain_stats.py) obtains a lower bound at the **observed depth marginals**. Sort each edge's depths across repetitions separately for each task. Pair equal ranks between neighbors and sum the maxima, including endpoints. For $x\le x'$ and $y\le y'$,

$$
\max(x,y)+\max(x',y')\le\max(x,y')+\max(x',y).
$$

Indeed $\max(x,y')-\max(x,y)$ decreases as $x$ increases. Removing inversions proves the sorted pairing minimizes each edge-pair sum. Every actual union contains at least the larger requested set, so the sorted sum is a lower bound even if IDs fail to nest.

This relaxation may break dependence between tasks. For example, two repetitions with task depths $(1,1),(2,2)$ on one edge and $(1,2),(2,1)$ on the next give a sorted interior cost of six. Both ways to pair intact repetitions cost seven. The bound says nothing about optimality in a population or under a different stopping rule.

## Reproduce the checks

~~~bash
python -m unittest discover -s tests -p "test_difference_exact.py" -v
~~~

The tests use rational arithmetic on every five-item difference string, independent task permutations, a fixed three-model chain and the adaptive counterexample above. Smaller denominators in the enumeration make both error directions observable. The adaptive example uses the protocol's actual risk budget and batch size.
