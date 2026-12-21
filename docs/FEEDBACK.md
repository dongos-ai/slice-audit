# Which feedback can a shared audit reveal?

A controller may choose the next checkpoint from **pass or block alone** and still use one hidden question order throughout a run. Disclosing just [which of 32 groups had the smallest sample](STRATA.md) can break that guarantee. [Replay three examples](../feedback.html). The distinction is whether the controller's history is already determined by the correct decisions up to its first error.

## The information boundary

Fix a finite labeled panel, the decision rule and a maximum of $E$ comparisons. A census scores every item and passes a comparison exactly when every task loses at most three percentage points of accuracy. Fix the controller's inputs and any private randomness independent of the audit orders. It may choose its next pair or stop based on its permitted history. Every possible selected model must give fixed answers per item, independent of batch membership, ordering and prior calls.

The auditor draws an independent uniform permutation per task, shared across comparisons. The mathematical result assumes ideal uniform draws. Public NumPy seeds reproduce examples. The 32 replay draws per run do not enumerate the order space. For a live run, [omit the replay seed](INTEGRATE.md) so each Fisher–Yates swap uses a bounded draw from the system random source. Keep the orders and any saved ranks private. An isolated scorer may see question IDs, but its code, mutable state, logs and tools must have no channel back to model selection. Hide IDs, depths, task identities, stopping reasons, charges, cache hits, timing, retries and failures. Abort on scoring failure without an approval. A callback returning a single Boolean cannot by itself enforce these conditions. They are assumptions about the whole system.

For any **fixed pair**, the [paired audit proof](DIFFERENCE.md) bounds the probability of a verdict disagreeing with its census by $1/d$. A truly passing pair can only be falsely blocked, and a failing pair can only be falsely cleared. The blocking test already pays for the number of tasks. We use this bound under the original random order law.

## Couple the first wrong decision to the census

Imagine running the controller with a perfect census at every step. With only binary verdicts, that defines one deterministic sequence of pairs, possibly shorter than $E$. Evaluate each of these hypothetical pairs on the same random orders as the actual run. Cache reuse must leave those evaluations unchanged.

If the first error occurs at step $i$, all previous verdicts were correct. The controller therefore chose exactly the census sequence through step $i$. Its error implies that the fixed pair at position $i$ on that sequence was misclassified. Take a union bound over these positions. At $d=40E$ the probability of **any wrong verdict** is at most $E/d=1/40$. This is an unconditional error bound for one run. It gives no conditional guarantee among approvals or among successfully completed runs. No conditioning on reaching step $i$ is needed. The conditional distribution of a reused permutation after earlier verdicts can be biased.

### One additional message after the first verdict

Allow one signal with at most $B$ possible values, fixed in advance as an alphabet. Its value may depend arbitrarily on the hidden transcript. Count observable silence as a value if silence is possible. There is one common first pair. For each possible signal, force that value into an otherwise perfect census run. This gives at most $B$ deterministic continuations, including any early stops.

Use $d_1=40E$ on the first pair and $d_i=40EB$ thereafter. If the first error is later, its pair lies on the forced continuation for the actual signal. Union over the first pair and **all** continuation positions, including those rarely selected. Thus

$$
\Pr(\text{any wrong verdict})
\le \frac{1}{40E}+\frac{B(E-1)}{40EB}
=\frac{1}{40}.
$$

This is a sufficient allocation for a single run. Repeated disclosures or choosing among several runs would require accounting for the additional histories. Reserving eleven bits in a cost replay sets $B=2048$ and raises the later thresholds. That replay measures the cost of the reservation on its selected sequence. It neither generates an extra signal nor estimates the frequency of leakage.

## What goes wrong without the reservation?

Take two comparisons on one task with $N=2048$, batch size 64 and $d=80$ throughout. Both initial models answer everything correctly. The first failing census loss is $k=\lfloor0.03N\rfloor+1=62$. With ties on every draw, the blocking stake stays zero and the count bounds remain undecided through draw 256. Starting at $S=2^{40}$, the clearing wealth updates to

$$
\left\lfloor W\left(1+\frac{62a}{256(R-62)}\right)\right\rfloor
$$

with $R$ items remaining before each draw. The four stakes are 59, 181, 230 and 230. Wealth rises from 51,994,222,560,527 after 192 draws to 380,975,253,248,825 after 256, crossing $80S=87,960,930,222,080$ for the first time. The first verdict and its depth are constant for every order.

The sampled set is a uniform 256-subset. After the verdict an observer who knows that set sends one integer. The controller uses the integer to fix a third model with exactly 62 errors before the second comparison. Its census always blocks. If all errors lie outside the first sample, the second comparison repeats the all-zero path and falsely passes. For any fixed set of $r$ items the chance of missing it is

$$
p_r=\frac{\binom{2048-r}{256}}{\binom{2048}{256}}.
$$

A fresh independent second order would give this particular path probability $p_{62}\approx0.0002217962$. The following two messages exploit reuse.

### Eleven bits for a cyclic gap

Place IDs 0 through 2047 on a circle. Send the first ID of a longest run of unsampled items, breaking ties by smallest starting ID. The model misses the indicated ID and the next 61 clockwise, wrapping if necessary. The receiver needs neither the gap length nor the sample.

Mark a uniformly chosen sampled ID. Every marked subset has the same probability. Its marked ID and the 256 successive counts of unsampled items between sampled neighbors uniquely specify it. Conversely, each weak composition of 1792 into 256 parts has exactly 2048 possible marked IDs, even for a periodic pattern. The gap vector is therefore uniform over $\binom{2047}{255}$ compositions. Marking the sample leaves its maximum gap unchanged.

For any $j$ specified gaps of length at least 62, subtract 62 from each before counting compositions. Inclusion-exclusion gives

$$
\Pr(\max\text{ gap}\ge62)=
\frac{\displaystyle\sum_{j=1}^{28}(-1)^{j-1}
\binom{256}{j}\binom{2047-62j}{255}}
{\binom{2047}{255}}
\approx 0.05728261194887488.
$$

This exact event probability is a **lower bound** on false clearance. Other paths can also clear.

### Seven bits for a fixed menu

Index a menu by $32a+b$, where $a\in\{0,1,2,3\}$ and $0\le b<32$. For each entry the model's 62 errors are

$$
1024c+32x+((ax+b)\bmod 32),\qquad c\in\{0,1\},\quad 0\le x\le30.
$$

Send the smallest index whose error set the sample misses entirely, or zero if none qualifies. Parallel distinct lines never meet. For unequal slopes, equality requires a linear congruence whose coefficient has greatest common divisor at most two with 32. There are at most two common points per copy, hence at least 120 distinct IDs in any pairwise union.

Each menu entry is missed with probability $p_{62}$. Any two are both missed with probability at most $p_{120}$. Subtracting every pairwise intersection from the sum of individual probabilities gives the lower bound

$$
\Pr(\text{false clearance})\ge
128p_{62}-\binom{128}{2}p_{120}
\approx0.027858798876171337>1/40.
$$

Both examples use deliberately designed messages. For any six-bit menu, at most 64 failing candidates are available and each must miss at least 62 items against the perfect reference. A union bound caps false clearance **through the all-zero prefix** at $64p_{62}\approx0.01419495803$. This leaves paths that contain observed errors unrestricted by that calculation. It establishes no minimum disclosure for violating the overall budget.

## What is new here?

The general idea of obtaining robustness from an almost deterministic output is established. [Goldwasser et al.](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ITCS.2020.79) formalize pseudo-deterministic streaming. [Adversarially Robust Coloring for Graph Streams, page 7](https://drops.dagstuhl.de/storage/00lipics/lipics-vol215-itcs2022/LIPIcs.ITCS.2022.37/LIPIcs.ITCS.2022.37.pdf#page=7) describes the link to adaptive inputs. [Nakkiran and Błasiok](https://arxiv.org/abs/1809.05596) study binary feedback for reuse of a holdout. Their statistical target concerns false discoveries. Here the target is agreement with an exact decision on a **fixed finite suite**. Reusing that suite cannot establish generalization to future items.

The project connects that argument to a [specific sequential test](DIFFERENCE.md), a [two-model cache with promotion and rejection](../src/incumbent.py), finite counterexamples and [a test with a forced reference path](DECISIONS.md). The forced path separates changes of incumbent from changes in score cost. Comparing Limited with Shared prices one sufficient 2,048-fold correction on a fixed sequence of challengers. Cheaper protections may exist. No general priority claim is intended.

## Reproduce the numbers

~~~sh
python -S scripts/eleven_bits.py
python -m unittest discover -s tests -p "test_eleven_bits.py" -v
~~~

The [witness](../scripts/eleven_bits.py) uses exact fractions and integer floors. The [tests](../tests/test_eleven_bits.py) independently walk every nonempty sampled subset of circles up to nine items, check all menu intersections and exercise the actual paired auditor. Seed 16 gives a gap beginning at 2040 that crosses the circle boundary. Seed 26 gives menu index 92. These selected seeds illustrate the mechanism. The probability calculations use the uniform sampling law.
