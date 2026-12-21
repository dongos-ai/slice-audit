# What does it cost to name the first failed task?

Fix the ordered offers, task order and all Boolean answers. The initial model is accepted. An approval must pass every task. A rejection must pass every task before its **reported first failure** and fail that task. Later tasks carry no requirement. Each revealed model–item answer costs one. The [solver](../scripts/first_bits.py) may choose arbitrary answers in hindsight. It has no prefix, batching or one-visit constraint.

The [verdict-only problem](PEAK-PROOF.md) can choose which task explains a rejection. Specifying the first failed task removes that choice. Each task now has a fixed list of obligations. A certificate for the full history projects to a certificate for each task, since any completion on that task can be combined with the true answers elsewhere. Conversely, forcing every task obligation forces the same history by induction over offers. The exact whole-suite cost is therefore the **sum of independent task minima**. This uses the assumption that unseen bits can vary independently, with no known identities between models or items.

## One task

Use `solve(n, counts, events)` with one entry per model in introduction order. The return value is a cost and a list of pairs $(a_i,b_i)$, the numbers of disclosed hits and misses for each model. Let $c_i$ be the true hit count, $d=\lfloor 3n/100\rfloor$ and $m=n-d$. A receipt can buy $0\le a_i\le c_i$ and $0\le b_i\le n-c_i$. Its remaining possible scores are the integers from $a_i$ through $n-b_i$.

| Event | Obligation for this task | Accepted for later offers |
|---|---|---|
| `initial` | None | Yes |
| `ship` | Pass | Yes |
| `clear` | Pass before failure elsewhere | No |
| `fail` | Fail here | No |
| `skip` | None after an earlier failure | No |

Let $J_i$ be the earlier accepted models. Taking the most adverse completion for each report gives necessary and sufficient inequalities.

$$
\begin{aligned}
\text{Pass:}\qquad & a_i+b_j\ge m &&\text{for all }j\in J_i,\\
\text{Fail:}\qquad & a_j+b_i\ge n+d+1 &&\text{for some }j\in J_i.
\end{aligned}
$$

For necessity on failure, simultaneously lower all earlier accepted scores to their revealed hits and raise the challenger to its highest possible score. Without a witness in that completion, the failure would disappear. A tie at the allowed drop passes.

## Two numbers suffice

Let $q$ be the largest hit count a future pass currently needs, initially zero. An accepted model $j$ adds the requirement $m-b_j$. Buying more than $m$ misses never helps. Once the outgoing hurdle $q'$ is fixed, choose $b_j=m-q'$. This is the least payment producing that hurdle, even when $q'=q$. Its feasible range follows from the available misses.

$$
\max(q,c_j-d,0)\le q'\le m.
$$

Each later required pass with true score $c_i$ also imposes $q'\le c_i$. That upper bound applies to a `clear` even though it never joins the accepted set.

For every failure pick one witnessing accepted model. If a chosen witness $j$ still has $r=c_j-a_j$ undisclosed hits, buy all $r$. Reduce the misses on **each** failure assigned to it by $r$. This remains feasible because $n+d+1-c_j$ is positive. At least one failure was assigned, so total cost cannot increase. Accepted models with no assignment can reduce their hits to their own incoming hurdle, or zero for the initial model.

Consequently some optimum designates a set of fully revealed hit counts as witnesses. Store $w$, the largest designated score so far, with zero meaning none. A new witness at or below $w$ cannot help. Undesignated hits may also prove failures, but the transformation ensures the designated ones already suffice.

| Event | Feasibility and payment from state $(q,w)$ |
|---|---|
| `initial` or `ship` | Require $q\le c_i$. Choose $q'$ above. Pay $m-q'$ misses plus either $q$ hits, keeping $w$, or $c_i$ hits, raising $w$ to $c_i$ when larger. |
| `clear` | Require $q\le c_i$. Pay $q$ hits. |
| `fail` | Require $w\ge c_i+d+1$. Pay $n+d+1-w$ misses. |
| `skip` | Pay zero. |

Only an acceptance changes the state. Keep the cheapest path to each state. Retain its predecessor and this model’s two payments to recover an actual receipt. An empty state set means the supplied scores and reports disagree.

## Why a short integer grid is exact

Fix the designated witnesses. The witness maxima and failure costs are now fixed. Write down one outgoing hurdle per accepted model. They form a nondecreasing integer sequence. Each has a lower bound $\max(0,c_j-d)$ and an upper bound equal to the minimum of $m$ and all later required pass scores. Every remaining payment is affine in these hurdles.

Among minimizing sequences choose the lexicographically largest. Take a maximal consecutive run of equal hurdles. If no bound within that run is tight, the whole run can move one unit up or down. Neighboring unequal integers leave room for either move. A nonzero cost slope allows an improvement in one direction. A zero slope allows a lexicographic increase. Both contradict the choice. Hence each distinct hurdle equals some lower or upper bound. The argument works for every witness choice, so the union of those endpoints and zero is enough.

With $T$ models, there are $O(T)$ hurdle values and $O(T)$ possible witness maxima. At an acceptance, scan outgoing hurdles in increasing order. Each incoming state becomes eligible once, when the scan reaches its own hurdle, provided the current score covers it. Retain the cheapest cost including hits for each resulting witness maximum. The miss charge $m-q'$ is then common to all transitions into that hurdle. This costs $O(T^2)$ arithmetic operations per offer and $O(T^3)$ in all. The active table uses $O(T^2)$ space and retaining predecessors uses at most $O(T^3)$. Integer widths depend on $n$, but the grid size does not.

## Worked example

Take $n=100$, scores $(90,93,87,97)$ and events `initial, ship, fail, clear`. One optimal receipt is $(0,4),(93,4),(0,11),(93,0)$. The two passes each need at least 97 bits on disjoint pairs of counts, $a_1+b_0$ and $a_3+b_1$. The failure needs at least 11 misses since the highest earlier score is 93. These bounds sum to **205**, attained by the receipt. If the last model had failed **before** this task, its event would be `skip`. Dropping its 93 hits and the second model’s four misses leaves an optimal cost of **108** for that different disclosure.

The [small exhaustive checks](../tests/test_first_bits.py) enumerate possible reveals and every compatible completion directly. Run `python -B -S -m unittest discover -s tests -p test_first_bits.py` from the repository root.
