# How many extra answers must a certificate buy?

[Acquisition study](ACQUISITION-RESULTS.md) · [Search proof](ACQUISITION-PROOF.md) · [Batch rule](BATCHES.md) · [Checker](../scripts/insertion_floor.py) · [Tests](../tests/test_insertion_floor.py)

On the large-first training log, proving the winning order's bill requires **36,552** extra answers along its own paths. Ruling out rival orders raises the lower bound to **1,672,648**. The batch search spent **1,764,124**. These numbers count additional answers beyond the original log.

## What must be proved

Fix the [Record](RECORD-PROOF.md) log, challengers, item order and batch size $b$. A cell is one challenger's answers on one task. Purchases extend prefixes in whole batches, including a short final batch. Unseen bits can vary freely within and across cells. An always-correct procedure must return the lexicographically first cheapest permutation $\pi$ **and its exact pooled bill** $B$ on every completion. For the lower bound we inspect the actual history after learning. Any other completion giving the same observations must admit that same answer.

Approvals and initialization have fixed bills. On each rejection consider the tasks $\pi$ visits through its first failure. Suppose an originally skipped cell on this path remains undecided. Keep all other cells fixed. Its remaining answers can make either the last required hit or the last required miss arrive on the final question. Both versions cost the full task size. Only the pass incurs a later positive charge, since the logged failure still lies ahead. The bill of $\pi$ differs, so one reported pair cannot serve both completions. Sum the decisive depths of these skipped cells to obtain the **mandatory** charge. An order alone can be known sooner.

## A rival with only one unknown task per rejection

Treat the logged paths and mandatory prefixes as known. Start from either the logging order or $\pi$. Move one task $t$ **earlier**, preserving all other relative positions. If the starting order already visited $t$, the move can only reorder known passes or bring a known failure forward. Otherwise $t$ matters only if it jumps ahead of that failure. Even if $t$ passes, the path still ends at that same known failure. Only $t$ can introduce uncertainty. A zero hurdle always passes for free.

For a rival $\sigma$, its bill must be at least $T=B+1$ if it precedes $\pi$ lexicographically, and at least $T=B$ otherwise. This must hold even under the **cheapest** completion consistent with the purchases. Different rivals may use different completions.

On a row reaching an unknown $t$, let $n$ be its size, $q>0$ its required hits and $C$ the known charge from just after $t$ through the blocker. After buying $d$ answers with $h$ hits and $u$ misses, define $\rho(x)=\min(n,b\lceil x/b\rceil)$. While undecided, the cheapest remaining comparison counted **from the start of the cell** costs

$$
g(d)=\min\{\rho(n-q+1+h),\ \rho(q+u)+C\}.
$$

All further misses attain the first option and all hits the second. At the decisive batch use $d$ for a failure or $d+C$ for a pass. The minimum cannot decrease as observations narrow the possible completions.

## Price the evidence

Let $L$ be the rival's pooled minimum before these extra purchases, including all fixed charges. For each relevant row $i$, tabulate $G_i(d)=g_i(d)-g_i(0)$ along its actual prefixes through decision. The cells are disjoint, so row minima are jointly attainable for this rival. Every certificate must gain at least $D=\max(0,T-L)$ in total.

Allow mixtures of depths within a row. This relaxation replaces the points $(d,G_i(d))$ by their upper concave envelope. Buy segments in decreasing gain per answer until reaching $D$. This respects each row's decreasing slopes, with ties taken in prefix order. For $D>0$, let $s$ be the last purchased slope. Every discrete choice satisfies

$$
G_i(d)\le s d + a_i,\qquad a_i=\max_x\{G_i(x)-s x\}.
$$

Thus the extra cost is at least $(D-\sum_i a_i)/s$. The checker confirms equality with the relaxed purchase cost using exact fractions and **all original points**. Zero required gain costs zero.

Round up to an attainable sum. Let $d_i$ be each decisive depth. If $n$ is divisible by $b$, costs are multiples of $b$. Otherwise choose $j$ rows taking their short final batch, from zero through the number with $d_i=n$. Possible totals are

$$
j n + k b,\qquad 0\le k\le \sum_i\lfloor d_i/b\rfloor-j\lfloor n/b\rfloor .
$$

The other rows each allow every whole-batch count through their limit. Take the smallest total meeting the fractional bound. Purchases past decision cannot help this inequality. Take the **maximum** bound among rivals moving the same task, since they can reuse evidence. **Sum** across different moved tasks, whose still-hidden cells are disjoint, then add the mandatory charge.

## Why a gap can remain

Take unit batches, tasks A and B of sizes 4 and 3 with hurdles 4 and 1, and A first in a tie. B fails after three misses and the logger stops. Hidden A is all hits. Ignoring common initialization, A-first must cost at least four to lose. Its minimum bills after zero through four purchases are $1,2,3,4,7$. The relaxed line reaches four after two answers. A real certificate needs three. Restricting the rivals can also leave constraints unused.

Run `python -B -S scripts/insertion_floor.py results --json` from the repository root. The [small tests](../tests/test_insertion_floor.py) compare the bound with exhaustive prefix certificates and check the [32-fold example](ACQUISITION-PROOF.md) where rounding raises one answer to a full batch of 64.
