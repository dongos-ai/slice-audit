# The bill for proving the cheapest order

[Try all 16 comparisons](../ordering.html#buy) · [First design](ACQUISITION.md) · [Batch amendment](BATCHES.md) · [Proof of identification](ACQUISITION-PROOF.md) · [Lower bound](INSERTION-PROOF.md) · [Example](../examples/learn_order.py)

With the large-first training log, the cheapest historical order would have cost **9,882,405 answers**. Establishing that fact took **1,764,124 additional answers** beyond the original 10,360,080. Every procedure that guarantees the first minimizing order and its exact bill needs at least **1,672,648** on this instance. The search is within **5.47%** of that lower bound. The optimal acquisition cost remains unknown.

Would the evidence pay for itself? On the later panel, the exact training winner saved only **17,216** more answers than the [worst-case order](CENSORED-RESULTS.md) selected from the large-first log for free. At that differential, it would take **103** panels of the same size and benefit to cover the extra answers. Even the lower bound requires 98. From the small-first log, the free order actually beat the training winner by 4,672 on the later panel. This arithmetic assumes a new charge for every future answer and does not predict future benefits. All source answers here were already available.

## How much information does a decision need?

A log ends at the first task failure for each rejected checkpoint. Reordering tests can reach tasks the logger never scored. Assume proposals, scores and question order stay fixed. Buy the next batch of up to 64 answers in one skipped task, paying for the entire batch. Only the log and purchased responses are available to the learner. Unseen answers may vary independently. This is a replay on archived correctness bits, without fresh inference.

| History and logger | Original log | Fill every gap | Price all orders | Sweep one order at a time | Recheck after a batch | Necessary for winner and bill |
|---|---:|---:|---:|---:|---:|---:|
| Training · large | 10,360,080 | 3,686,654 | 3,296,406 | 3,251,057 | **1,764,124** | 1,672,648 |
| Training · small | 12,647,433 | 1,399,301 | 1,009,053 | 909,551 | **437,956** | 420,257 |
| Transfer · large | 5,631,183 | 1,738,933 | 1,567,022 | 1,556,654 | **829,718** | 822,098 |
| Transfer · small | 7,000,222 | 369,894 | 197,983 | 138,015 | **83,641** | 72,876 |

Only the first numeric column counts answers already in the log. Every other column counts **additional** answers. The last column is a lower bound. The batch rule used 39.40% to 51.85% fewer additional answers than the sweep. Relative to the lower bounds it spent 5.47%, 4.21%, 0.93% and 14.77% extra in table order. Total paid for the search includes the log. The training totals were 12,124,204 and 13,085,389. The more expensive logger left fewer gaps, yet starting with it still cost more overall.

**Every price.** To price all 40,320 permutations exactly, each hidden positive-hurdle task must be decided. While it is unresolved, the same prefix can pass or fail on the final bit. Put that task first and the logged failure second. Both versions buy the entire hidden task. Only the passing one pays the positive charge for the logged failure. Conversely, knowing every decisive prefix suffices. The [proof](ACQUISITION-PROOF.md) gives an exact instance cost and sharp endpoints.

| History and logger | Hidden tasks | Hidden failures | Lowest possible extra | Actual extra | Highest possible extra |
|---|---:|---:|---:|---:|---:|
| Training · large | 2,443 | 35 | 1,451,136 | 3,296,406 | 3,514,874 |
| Training · small | 494 | 35 | 438,208 | 1,009,053 | 1,038,113 |
| Transfer · large | 1,140 | 5 | 698,368 | 1,567,022 | 1,670,838 |
| Transfer · small | 101 | 5 | 83,712 | 197,983 | 205,407 |

There were no hidden zero-hurdle tasks. The two loggers begin with different observed prefixes. They agree on the total price of learning every bill, 13,656,486 in training and 7,198,205 on transfer. Buying every remaining answer would bring those totals to 14,046,734 and 7,370,116.

**One winner.** For each order, minimize its price over completions of the missing cells. Work backwards through a rejection. A known failure replaces the cost of the suffix. A pass adds to it. An unresolved cell takes the cheaper of its earliest failure and earliest pass plus the remaining suffix. Initialize this way for every order and update only the affected row after buying a batch. Select the lexicographically first order with the smallest possible bill. If the cost on all its visited paths is known, the order attains that bound and wins every completion. Otherwise buy evidence.

The first [search](../src/learn_order.py) resolved all reached tasks of the current order before looking for another. On large-first training it bought 98.62% of the answers needed to price everything. In a [two-task example](ACQUISITION-PROOF.md#a-32-fold-gap-in-the-stated-search), it bought **2,048** where **64** were necessary and sufficient. This motivated the [second search](../src/batch_order.py). For each rejection, identify the first undecided task reached by the current best order. Select the widest attainable interval for that rejection per remaining answer in the task. Buy one batch. Recompute the leader. The priority is a heuristic.

**Ruling out rivals.** On large-first training, pricing the winner's own hidden tasks requires only 36,552 answers. The hard part is excluding an earlier tie or a cheaper rival. Moving a single task forward in the winning or logging order creates rivals whose remaining evidence is disjoint across moved tasks. A [fractional relaxation and integer rounding](INSERTION-PROOF.md) certify another 1,636,096 necessary answers. These are hindsight bounds. The algorithm cannot read them. Across 128 small histories, exhaustive enumeration confirmed that the bound never exceeded the cheapest feasible certificate. A two-task counterexample gives a lower bound of two where three purchases are necessary.

![Acquiring a single exact decision cost between 42% and 54% of identifying every price. The sweep was more expensive in all four logs.](../results/batches/figure.svg)

## Which change helped?

The four variants start with the same original log and scorer. Each can switch away from a candidate **before** finishing a sweep over all offers. Chronological priority means the first eligible rejection in archived run and offer order. Width means the largest ratio defined above. A task recheck waits for a decisive outcome in that one cell. A batch recheck may move away sooner. Each entry shows extra answers and, in parentheses, requests to the scorer.

| History and logger | Chronological · task | Chronological · batch | Width · task | Width · batch |
|---|---:|---:|---:|---:|
| Training · large | 1,890,445 (29,570) | 1,888,781 (29,544) | 1,765,084 (27,607) | 1,764,124 (27,592) |
| Training · small | 458,564 (7,169) | 461,508 (7,215) | 437,956 (6,846) | 437,956 (6,846) |
| Transfer · large | 879,183 (13,751) | 879,183 (13,751) | 829,718 (12,977) | 829,718 (12,977) |
| Transfer · small | 84,524 (1,322) | **81,657 (1,277)** | 84,601 (1,323) | 83,641 (1,308) |

The largest improvement on the large-first training log came from reconsidering the order **between tasks**. Even the earliest-offer, whole-task rule saved 1,360,612 answers relative to a sweep. Prioritizing uncertainty then saved 125,361. Checking after every batch saved only 960 more. With width priority, two histories tied the whole-task control exactly. In the other two, one partially read task remained at termination, with 1,216 and 960 answers charged respectively. With chronological priority, earlier checks cost 2,944 more on small-first training. On small-first transfer, chronological batch checks beat the proposed search by 1,984.

The sweep used [5, 6, 6 and 7 rounds](../results/learning/) in table order, including the terminal check. Its scorer calls were 50,838, 14,223, 24,340 and 2,158 across 2,409, 437, 1,134 and 66 cells respectively. The small example's factor of 32 illustrates a possible failure mode. It would greatly overstate the benefit on these panels.

## Scope and independent checks

Every replay found the same first optimum within a panel. Training had two minimizing orders, the first **2 3 4 7 1 0 5 6** at 9,882,405. Transfer had 24, the first **2 4 7 0 1 3 5 6** at 5,537,425. Tie counts come from the full archive. To see why, take two tasks of size 64 that need one hit each. A is first by index and fails after 64 misses. A first must win at 64 plus initialization. B first can tie by failing or cost 128 by passing. The winner and bill need no purchases, yet the tie count is unknown. Indices are zero-based in the published task list. The latter is hindsight. The [original frozen training order](ORDERING-RESULTS.md) cost 5,557,329 on transfer. Learning each panel separately cannot support another out-of-sample claim.

The first search followed the [acquisition design](ACQUISITION.md). The [batch amendment](BATCHES.md) followed inspection of that search. The three controls followed the four batch results. All of these are retrospective comparisons on the 35 training and 18 transfer runs. None counts the cost of CPU search, model loading, or changed future proposals.

Run from the project root. The first four checks use only the Python standard library.

~~~bash
python -B -S scripts/acquisition_price.py results --json
python -B -S scripts/learn_certificate.py results --json
python -B -S scripts/insertion_floor.py results --json
python -B -S scripts/batch_certificate.py results --json
bash censored.sh
~~~

The sweep verifier independently reconstructs purchases from the original log. The batch verifier reads each [request sequence](../results/batches/), checks the charged prefixes and responses, and proves the final pair using only those observations. It compares with the full archive afterwards. This proves sufficiency of the evidence. To check the exact priority and stopping choices, the shell replay regenerates all 16 sequences and compares their decompressed contents. The [integration example](INTEGRATE.md) uses the installed API.
