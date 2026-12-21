# When can a weight load be avoided?

[Design](RESIDENCY.md) · [Interval checker](../scripts/resident_bound.py) · [Exhaustive tests](../tests/test_resident_bound.py)

Take the compressed visit sequence **A B C A B C**. With two slots and a cold start, four loads suffice. Load A and B, replace B with C, hit A, replace A with B, then hit C. To finish on three loads, A and B would both have to stay resident during the first C. Thus four is optimal. Least recently used replacement pays six loads. Both schedules make five switches.

## Count the reuses that can coexist

Fix a sequence of $T$ visits with no adjacent duplicates and $k\ge1$ equal slots. Each request needs its model resident. Loading an absent model costs one. Eviction is free. There is no prefetch, bypass, or initial residency. Weight evictions leave purchased answers intact.

Between consecutive visits $p<i$ to the same model, a hit at $i$ requires keeping that model across every intervening request. Associate one saved load with the integer interval $[p+1,i-1]$. At each visit, at most $k-1$ such intervals can cover that position. The requested model occupies the remaining slot. Intervals for the same model have disjoint interiors, and neither endpoint spends spare capacity.

Conversely, take any selection respecting these capacities. At each visit keep exactly the requested model and those whose selected intervals cover that visit. Moving to the next visit, every required model other than the new request was already resident, either as the previous request or in a continuing interval. Evict unneeded models before loading the new request. An incoming selected reuse is a hit. An unselected one is a miss because the model was unnecessary at the immediately preceding, distinct request. This realizes the selection exactly. The **minimum number of loads is $T$ minus the largest feasible selection size**.

## A greedy optimum without simulating evictions

Represent the spare capacity by $k-1$ lanes of disjoint integer intervals. Every feasible selection admits such a placement. In increasing order of left endpoints, an interval can always enter a free lane, since otherwise its first position would exceed capacity. Lanes are bookkeeping and need no fixed association with physical slots.

The checker processes potential reuses by **increasing right endpoint**, the order in which they close. Assign each to the compatible lane with the **latest** preceding end, where an unused lane ends at $-\infty$. Reject it if no lane is available. For a reuse from $p$ to $i$, compatibility means the preceding end is at most $p$.

To prove optimality, take a maximum placement agreeing with all earlier greedy choices, including lane assignments. If greedy rejects the next interval, every lane already conflicts with it. Otherwise let greedy choose lane $G$.

- If the maximum placement uses another lane $H$ for the interval, exchange the two lane tails starting with the current decision. The interval fits $G$. Everything remaining on $G$ can follow the prefix on $H$, whose preceding end is no later.
- If the placement omits the interval, insert it on $G$, removing the first remaining interval there if it overlaps. Every later interval on that lane starts after the removed one's end, which is at least the current end. The count cannot decrease.

An optimum thus agrees through every decision. The checker stores sorted lane ends and searches for the last compatible one. Newly placed ends append in order. Unused lanes take no memory. With one slot no reuses fit, giving exactly one load per compressed visit.

## How many slots eliminate all reloads?

For a nonempty run, a single load per model requires retaining it throughout its **closed** lifetime from first through last visit, including one-visit models. Peak lifetime overlap is necessary and sufficient. Load each model on first demand and evict immediately after its last visit. For an empty trace the answer is zero.

The [tests](../tests/test_resident_bound.py) enumerate compressed traces through seven visits up to renaming. A separate dynamic program considers every subset of old residents that can coexist with each request. It checks both the minimum bill and the first capacity achieving one load per model. The bound fixes the order and answers. It does not optimize the auditor, predict device throughput, or make an offline schedule available to an online controller.
