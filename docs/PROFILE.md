# A checkpoint audit with a reusable pilot

**Can one task's pilot help choose how to test a different task?** Yes, when the candidate is fixed, the pilots are synchronized and the random orders are independent. The distinction matters. If a task's own observed errors chose the most favorable statistical test for those same errors, the following guarantee would need a new proof.

[Protocol](CHECKPOINTS.md) · [Decision code](../src/profile.py) · [Sampling code](../src/race.py) · [Exact tests](../tests/test_routing_proof.py)

## Decision and guarantee

Fix the suite, reference scores, candidate scores, task boundaries and risk budget before drawing samples. Each item has one candidate error bit. Scoring an item alone or in any requested batch must return that same bit. The audit draws uniformly without replacement within the designated populations, with independent orders across tasks. Probabilities below refer to this randomization. No distribution of model updates or independent question labels is assumed.

For a task of size $N$ with $r$ reference errors, set $k=r+\lfloor 3N/100\rfloor+1$. The full audit blocks if any task has at least $k$ candidate errors. At $N=500$ and $r=180$, 195 errors pass and 196 block. A task with $k>N$ passes automatically. Let $G$ count the remaining tasks. If none remain, the candidate passes without sampling.

**Claim.** For one fixed candidate, the probability of clearing a failing candidate is at most $1/40$. The probability of blocking a passing candidate is also at most $1/40$. The result covers every permitted stopping time. The two bounds concern different truths. The [retention audit](METHOD.md) answers another question about the fate of previously correct answers.

## What the first 64 judgments buy

In each active task, the routed method pays for a uniform pilot of up to 64 items. It compares reference and candidate correctness. For task $g$, calculate the fraction of changed bits on the pilots of **all other tasks combined**, including fixes and losses. If more than 12% changed, keep the single uniform order for $g$. Otherwise split its order into two subsequences, A for reference successes and B for reference errors. Preserve the relative order and all results already seen in each cell.

For a paired task, the pilot loss rate among previously correct items in other tasks also selects extra mixture weights. That rate is rounded to a fixed grid. With no eligible items in those other pilots the default mixture remains. With a single active task [the driver](../src/releases.py) uses the fixed paired design. The cutoffs, grid and allocation rule influence cost. The proof tolerates a poor guess.

### Why the pilot can count

Fix **one** task $g$ and condition on the initial pilot transcripts in the other tasks. Those pilots always run in full before the first decision, regardless of what $g$ reveals. Consequently the branch and prior for $g$ are fixed, and its original order is still a uniform permutation.

- In the uniform branch, retain the original permutation law. Do not additionally condition on the task's own reference composition.
- In the paired branch, additionally condition on the task's sequence of A/B memberships. Every interleaving with those memberships corresponds to exactly $N_A!N_B!$ equally likely pairs of within-cell orders. The two orders are independent and uniform. The items already drawn are prefixes of these orders, so both prefixes enter the likelihood. Conditioning on the membership pattern requires no candidate labels.

The same argument handles a paired first probe whose prior uses only the other tasks. After the first probe, each task's next cell and batch size depend only on its own observed history. The scheduler can serve a suspect task first or stop the whole audit on a block. Imagine running $g$ alone to resolution with its chosen orders, branch and prior. A real decision for $g$ lies on that same path. Another task can delay it or prevent it from being reached. This avoids conditioning on the later scheduling history or on the event that $g$ was tested again.

## The integer test

For one cell of size $n$, let $m$ items have been drawn with $x$ errors. If the cell contains $f$ errors in total, the probability of the **ordered error sequence** is

$$
L(f)=\frac{\binom{f}{x}\binom{n-f}{m-x}}{\binom{n}{m}\binom{m}{x}}.
$$

Take impossible binomial coefficients as zero. Multiplying the two cell probabilities gives the likelihood of a task's observed history. At every draw the selected cell is predictable from the past. Conditional draw probabilities therefore multiply along the realized path. The cell denominators are common to all proposed counts and cancel.

For clearance, the null is $H_C=\{(f_A,f_B):f_A+f_B\ge k\}$. For blocking it is $H_B=\{(f_A,f_B):f_A+f_B\le k-1\}$. Each direction uses a fixed probability mixture over feasible count pairs, with integer weights $w_u$. Write $L_t(u)$ for the two-cell likelihood at look $t$ and compute

$$
E_t(H)=
\frac{\sum_u w_u L_t(u)}
     {(\sum_u w_u)\max_{v\in H} L_t(v)}.
$$

Clear at $E_t(H_C)\ge 40$ and block at $E_t(H_B)\ge 40G$. If one truth is already impossible, the observed counts decide directly. A census always decides. The implementation compares integer products with an inclusive threshold. Floating-point heuristics choose which rows to ask for next and which discrete prior to use.

### Maximizing over all nuisance counts

For $x\le f<n-m+x$, adjacent positive likelihoods have ratio

$$
\frac{L(f+1)}{L(f)}
=\frac{(f+1)(n-f-m+x)}{(f+1-x)(n-f)}.
$$

Both factors $(f+1)/(f+1-x)$ and $(n-f-m+x)/(n-f)$ are nonincreasing. A mode when $m>0$ is $\lfloor(n+1)x/m\rfloor$ clipped to the feasible range. With no draws every count ties. If the two individual modes obey the null, their product is a maximum. Otherwise a maximum exists on the boundary. Starting from any feasible count pair, move one coordinate at a time toward its chosen mode until the boundary is reached. Each move weakly increases the likelihood.

On a boundary $f_A+f_B=s$ the product is log-concave along the feasible integer interval. Compare neighboring products by cross multiplication of the cell ratios and binary search for a peak. This takes logarithmically many ratio comparisons. Integer arithmetic cost grows with cell size. Taking just one plausible split of the total would generally underestimate the denominator and could make the stopping rule unsafe.

## Why arbitrary looks are covered

Continue under the conditioning for a single task. Suppose the true count pair $v$ belongs to the tested null. Let $P_v$ denote the law of the ordered bit history under $v$ and $Q$ the probability law obtained by drawing one count pair from the fixed mixture and following the same sampling rule. On every history of positive $P_v$ probability,

$$
E_t(H)\ \le\ R_t=\frac{Q(\text{history through }t)}{P_v(\text{history through }t)}.
$$

$R_0=1$. Summing the next-step likelihood ratio over all possible extensions under $P_v$ gives conditional expectation at most $R_t$. Some extensions can have positive mixture mass and zero true mass. This is why the supermartingale inequality is sufficient. The profiled statistic itself need not be a martingale.

At the first crossing of a threshold $d$, or at the census if no crossing occurs, the expected stopped ratio is at most one by repeated conditional expectation over the finite horizon. Since the ratio is nonnegative and at least $d$ on crossing, the crossing probability is at most $1/d$. Average over the pilot conditioning to obtain the same bound unconditionally.

For a failing candidate, fix any one truly failing task before the draws. A false clearance requires that task to clear, with probability at most $1/40$. For a passing candidate, a false block can come from any of the $G$ active tasks. A union bound gives $G/(40G)$. The task decisions may be dependent.

## Checks and limits

Run the following from the repository root with NumPy installed.

~~~bash
python -m unittest discover -s tests -p "test_routing_proof.py" -v
~~~

The tests compare the implemented decisions with direct counts of ordered draws and a full scan over cell totals. They run the real two-task scheduler on all $24^2=576$ pairs of permutations of two four-item tasks, checking pilot reuse, both branches, ties, external prior selection and query accounting.

A separate recursion integrates the random pilot composition and every subsequent batch response using rational probabilities. At the public thresholds it checks 680 combinations of populations and designs across three small task configurations with $G=2$. The largest false-clear probability is $61/17325$ and the largest per-task false-block probability is $1/715$. Both error types actually occur. These small examples are regression tests. The inequality above supplies the general guarantee. [The additional path counts](../results/checkpoints/exact.csv) cover a fixed initial design.

A replay seed makes a run reproducible. The guarantee assumes fresh, independently randomized orders for a model fixed before selection. Reusing known orders to tune the candidate, choosing among multiple tests on a task's own pilot or changing answers with batch composition can undermine it. Multiple releases require separate risk accounting. The result says nothing about unseen production traffic.

## Related work

[Waudby-Smith and Ramdas](https://arxiv.org/abs/2006.04347) develop confidence sequences for finite populations sampled without replacement, including a prior-to-posterior ratio construction. [Spertus, Sridhar and Stark](https://arxiv.org/abs/2409.06680) study sequential inference across strata with composite hypotheses and adaptive allocation. Slice Audit applies these ideas to checkpoint decisions, combining an integer two-cell profile search with a synchronized pilot whose other tasks select each task's design. No claim of priority for the underlying statistical methods is intended.
