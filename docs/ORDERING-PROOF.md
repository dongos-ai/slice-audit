# Which task should Record check next?

**Once a task fails, Record can skip every later task on that offer.** Checking frequent failures early sounds attractive. But two tasks can fail on exactly the same offers. After checking the first one, the second may have lost all its value for stopping early.

[Fit an order](../src/task_order.py) · [Run the example](../examples/task_order.py) · [Use the API](INTEGRATE.md#fit-a-fixed-order-for-record) · [Check the tests](../tests/test_task_order.py)

## Three tasks, three rejections

Give each task one question. The initial model answers all three correctly, so each challenger must answer all three correctly. Every visited task costs one answer. Here are the full results for a constructed training history.

| Offer | A | B | C | Paid in A B C | Paid in A C B |
|---|---|---|---|---:|---:|
| 1 | Fail | Fail | Pass | 1 | 1 |
| 2 | Fail | Fail | Pass | 1 | 1 |
| 3 | Pass | Pass | Fail | 3 | 2 |
| **Total including three initial answers** | | | | **8** | **7** |

A and B each fail twice. C fails once. After checking A, only offer 3 still needs a decision. Checking C next stops it immediately. No order can do better. All three offers need a first question, and no single task blocks all three. At least one offer therefore needs a second question.

## Fix the question being optimized

Choose **one permutation** of the tasks for all offers across all supplied training trajectories. Count each purchased model–question answer once. Add the bills across runs, so a long run with many purchases can contribute more than a short one. Each trajectory starts with its own accepted model and its own task records.

The complete training matrices fix the challengers, answers, task boundaries and within-task item order. The batch size stays fixed. The [Record policy](RECORD-PROOF.md) accepts exactly when every task passes. The first offer therefore has the same verdict in every order. The same accepted history gives the same thresholds on the next offer. By induction, every order has the same approvals and the same set of failing tasks on each rejection.

The **reported first failure can change**. If the next challenger depends on that report, or on elapsed time or purchased IDs, fixing one input matrix may no longer describe both runs. The optimization here keeps the offer sequence fixed.

## Price every task once

For a task of size $n$, let $d=\lfloor3n/100\rfloor$. If the highest accepted score so far is $p$, the passing threshold is $h=\max(0,p-d)$. Start the initial model at $h=0$. For a model with $c$ correct answers in the full training row, the first decisive prefix ends at

- the $h$th hit if $c\ge h$, with zero questions when $h=0$, or
- the $(n-h+1)$th miss if $c<h$, when even a perfect suffix cannot pass.

Round the position up to the end of its batch, capped at $n$. Call this task cost $v_{ri}$ for offer $r$ and task $i$. It is what Record would pay **if it reached that task**.

An accepted model must also establish the next threshold $\max(h,c-d)$. If $c>h+d$, the threshold rises and the exact count is needed. Buy the full task. Otherwise the threshold stays fixed once $n-h-d$ misses rule out any increase. Buy through the later of that miss and the passing hit, with the same rounding. A required count of zero costs nothing. This includes the last promotion because Record stays ready to continue.

Sum the resulting depths for all initial and promoted models into `base`. Every order pays this same amount. A rejected model buys no cleanup and changes no threshold. Its only charge is the sum of the visited $v_{ri}$ through the first failure.

## Only the set of remaining tasks matters

Let $U$ contain all tasks. For each rejected offer $r$, let $F_r$ be its nonempty set of failing tasks. Suppose the common order has already visited the tasks outside $R\subseteq U$.

**Offer $r$ reaches the next task exactly when $F_r\subseteq R$.** A failure outside $R$ would already have stopped it. If every failure is still in $R$, every task checked so far passed. The sequence of those earlier tasks has no further effect.

For each possible failure set $F$, pool the costs of task $i$ over rejections with that exact set. Then sum over the failure sets still in play.

$$
B_i(F)=\sum_{r:F_r=F}v_{ri},
\qquad
C_i(R)=\sum_{F\subseteq R} B_i(F).
$$

For $i\in R$, the next check costs $C_i(R)$ across the training panel. This includes offers passing $i$ and offers failing it. In the example $C_B(\{B,C\})=C_C(\{B,C\})=1$, but only C eliminates the final offer.

Let $D(R)$ be the minimum additional rejection cost from this state. Then

$$
D(\varnothing)=0,\qquad
D(R)=\min_{i\in R}\left[C_i(R)+D(R\setminus\{i\})\right].
$$

Every order has a first remaining task $i$. It pays exactly the displayed first term and leaves the smaller problem in the second term. Conversely, appending a minimizing order for that smaller problem attains the sum. Induction on $|R|$ proves the optimum is `base` plus $D(U)$. Taking the smallest task index at each tie yields the lexicographically first minimizing permutation.

The **greedy control** ranks tasks once by the number of rejections failing that task divided by $C_i(U)$, largest first. A zero-cost task cannot fail and receives ratio zero. Equal ratios use increasing task index. The control keeps that ranking throughout, but its actual bill still uses the shrinking sets $R$. The [study design](ORDERING.md#learn-from-the-prior-panels) specifies both rules. The [frozen fit](FITTED-ORDER.md) records their training orders and costs.

## How much work does the search take?

With $k$ tasks, the solver uses one bit per task to index $2^k$ subsets. Start each row at $B_i(R)$. For each task $j$ in turn, add row $R\setminus\{j\}$ to row $R$ whenever $j\in R$. After each step the sums allow any subset of the processed tasks to be absent. The source row excludes $j$, so the update counts each possibility once. After all $k$ steps the rows contain $C_i(R)$.

For $M$ training rows of width $N$, counting positions takes $O(MN)$ work. The subset sums use $O(k^2\,2^k)$ additions and the recurrence takes $O(k\,2^k)$ comparisons and additions. The tables store $O(k\,2^k)$ integers. Training can stream one trajectory at a time, with temporary position arrays no larger than a task. The implementation caps $k$ at 16, or 65,536 subsets. With no rejections all orders tie.

The [tests](../tests/test_task_order.py) compare the predicted bill with actual `audit_peaks` calls under every permutation on small suites. For new offers freeze the chosen order before scoring. The example changes which tasks fail together and reverses the ranking. The optimum concerns the supplied training answers only. Switch prices, wall time and performance on new trajectories require separate evidence.
