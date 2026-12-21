# The price of disclosing the first failure and buying in order

[Study design](PRICE-OF-ORDER.md) · [Verdict certificates](PEAK-PROOF.md) · [Arbitrary answers with a first failure](FIRST-BITS-PROOF.md) · [Verifier](../verify_order.py)

## Eight answers, five different prices

Consider two tasks, each with zero tolerance. Read each string from the left. A one means correct.

| Model | Task X | Task Y |
|---|---:|---:|
| Initial | 1 | 011 |
| Challenger | 1 | 001 |

The challenger passes X and fails Y. With X first, **each restriction adds one answer**.

| Requirement | Paid | Why |
|---|---:|---|
| Force the verdict | 4 | Only Y can prove rejection. It needs both initial hits and both challenger misses. |
| Name the first failure | 5 | Also show the challenger hit on X. That clears X even if the initial answer is unknown. |
| Buy prefixes | 6 | The second initial hit on Y comes at depth three. |
| Buy batches of 64 | 7 | A short task forms one batch. The challenger now costs three on Y. |
| Run [Lazy](PEAK-ONLINE.md) | 8 | Lazy first reads the initial X answer as well. |

Put Y first and the bills become **4, 4, 5, 6, 6**. No proof about X is needed. This is a constructed example. The [test](../tests/test_order.py) enumerates all subsets and all completions of the eight answers.

## Why the tasks separate

Fix the offered models, task order and correctness table. Start with the initial model accepted. For a task of size $n$ set $d=\lfloor 3n/100\rfloor$. A challenger passes when its score plus $d$ reaches the highest score among **all** earlier accepted models on that task.

Each model–item answer costs one, counted once however often it is used. Each hidden bit may take either value, with no known identities linking models or tasks. An offline solver sees the table. Its selected answers must force the reports under **every** completion. The choice of which answers to show conveys no additional information. The initial model and every later promotion may serve as references.

On a promotion every task must pass ($\texttt{ship}$). On rejection the tasks before the first failure must pass ($\texttt{clear}$), that task must fail ($\texttt{fail}$), and the rest are unconstrained ($\texttt{skip}$). A rejected model never becomes a reference, even where it cleared.

Any full certificate must force these obligations separately. Change hidden answers on one task and leave every other task at its true values. If an earlier report changes, the certificate has already failed. Otherwise the first violated obligation changes the verdict or the identity of the first failure. Conversely, forcing each obligation suffices by induction over offers. Task costs add, so combining one optimal certificate per task attains the sum of their minima. **Rows within a task remain coupled** through repeated use of accepted models. With verdicts alone, the choice of which task proves a rejection also couples tasks.

## Forward calculation for prefixes

At depth $k$ let $a$ be the hits and $z=n-k+a$ the largest possible score. Across earlier accepted rows keep $L=\max a$ and $H=\max z$. Both extremes are attainable. A pass requires $a+d\ge H$ and a failure requires $z+d<L$. These conditions are exact because all hidden bits may be completed adversely, and equality passes.

The [forward solver](../scripts/forward_prefix.py) starts at $(0,0)$ with cost zero. Choose one final depth per row from the multiples of the batch size through $n$, also allowing $n$ itself. Charge $k$.

* For the initial row or a promotion, consider each admissible depth and replace the state by $(\max(L,a),\max(H,z))$. The initial row needs no pass.
* For a rejected row keep the state. Use the cheapest depth proving its obligation, zero for a skip.

The state determines every future constraint. Retain the cheapest path to each state, with predecessors to recover the actual depths. A no-costlier state with greater or equal $L$ and smaller or equal $H$ can follow every continuation of the other state. This dominance persists under both maximum updates. A future required pass with true score $c$ also rules out any current $H>c+d$. With no remaining failure the lower bound is irrelevant, and with no remaining pass the upper bound is irrelevant. No threshold is owed after the final offer.

## Independent reverse calculation

Let $F(L,H)$ be the least suffix cost given earlier bounds. The [backward checker](../scripts/backward_prefix.py) starts at the end with $F=0$. It represents the function as

$$
F(L,H)=\min_j\{f_j(L)+g_j(H)\},
$$

where each $f_j$ is nonincreasing and each $g_j$ is nondecreasing. Infeasibility costs infinity. Going backward, a failure adds the least qualifying depth to every $f_j$, a clear adds its price to every $g_j$, and a skip does nothing.

On a promotion minimize over $j$ and all depths satisfying $H\le a+d$ the expression

$$
k+f_j(\max(L,a))+g_j(\max(H,z)).
$$

Since $f_j(\max(L,a))=\min(f_j(L),f_j(a))$, the first branch retains $f_j(L)$ with a new function of $H$. All second branches together produce **one** function of $H$ with zero lower cost. Raising $H$ only removes choices and increases or preserves each surviving cost. This proves closure by induction and adds at most one term per promotion.

For $H\le z$, each depth contributes a constant through $\min(z,a+d)$. A descending sweep takes the minimum of those constants. For $z\le H$, feasible depths satisfy both $z\le H$ and $a+d\ge H$. They form a suffix in increasing depth order, so a cumulative minimum suffices after adding the common $g_j(H)$. The branches agree at equality. Minimize $k+F(a,z)$ over initial depths to finish.

For [arbitrary bits](../scripts/bit_check.py) use the same reverse identity. A promoted row of true score $c$ can buy hits $a$ and misses $n-z$ separately. Hits range from $\max(0,H-d)$ to $c$. It suffices to consider $z\ge\max(c,H)$ because increasing a smaller upper score to $H$ saves misses without changing the next state. Thus each branch minimizes its hit and miss costs separately by scanning all counts. This checks the [forward arbitrary-bit proof](FIRST-BITS-PROOF.md) without using its reduced grid.

## Reading the bounds

The [constructor](../scripts/order_study.py) reoptimizes at each restriction. Consider 100 items, a perfect initial model and a challenger with no hits. A failure needs 104 answers between them. Prefixes of 100 and 4 are optimal. Rounding each up to a batch boundary costs 100 + 64 = 164. Buying 64 on each model proves the same failure for 128, the batched optimum.

The verifier checks the submitted answers or depths, the required inequalities and equality of the bills to the reverse optima. Run `python -B -S verify_order.py --exact` to replay the online controls too.

An exact online transcript supplies a feasible offline certificate because every completion preserving the purchased answers produces that transcript. The observed excess over the batched minimum therefore bounds potential savings from above. It need not be achievable online. These are answer counts on fixed trajectories. A chooser reacting to a different reported failure may offer different models. Switch costs and runtime require separate evidence.
