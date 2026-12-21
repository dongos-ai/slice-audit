# Can one model answer serve two audits?

[Explore the replays](../chains.html) · [Protocol](CHAINS.md) · [Proof and counterexample](DIFFERENCE.md) · [Results](../results/chains/summary.json) · [Run the callback](../examples/chain.py)

**Sharing the question order saved 14.01% of paid scores on average** compared with drawing a fresh order at every checkpoint comparison. Both policies cached every reusable answer. Both started with an empty cache. Shared order missed one real regression, and a machine that can hold only one model may spend more on reloads than it saves on scores.

The [previous study](TRAJECTORIES.md) found only 0.61% savings over its sequential baseline when every candidate had to become a fully scored reference. Here the team needs only a decision for each adjacent pair. It can buy partial results on both sides. These are different workloads and comparators. If a downstream team needs a complete accuracy report for every model, it still needs a full sweep.

![At the median local difference the shared order costs 8,640 scores versus 10,087 with fresh orders.](../results/chains/figure.svg)

## Where the savings come from

Consider three fixed checkpoints A, B and C. The first audit compares A with B. The second compares B with C. Both ask B questions. With a separate random order on each audit, some questions coincide by chance. With the same random order on a task, the shorter request is entirely inside the longer one. If the audits request 384 and 640 answers on that task, B pays for 640. Each audit can still stop at a different point.

The figure shows actual requests across eight tasks at step 32,500 of `fineweb-pro-1B-4`, replay 11. Fresh order asked B for 6,592 and 7,168 answers and reused 3,673. Shared order asked for 6,656 and 6,912 and reused 4,928. The paid total is the sum of the two requests minus overlap. Calculate that overlap separately per task before adding up the shared prefixes.

| All 576 replays per policy | Scores requested | Reused | Scores paid |
|---|---:|---:|---:|
| Fresh orders | 225,119,708 | 56,583,771 | 168,535,937 |
| Shared order | 225,551,582 | 80,634,608 | 144,916,974 |
| Full sweep | 235,843,712 | 0 | 235,843,712 |

Without reuse, shared order actually requested **431,874 more scores** (+0.19%). It recorded 24,050,837 additional cache hits. The net reduction was 23,618,963 paid scores. These are pooled counts. A score is a single model answering one question. The answers already existed in AI2’s [DataDecide archive](CHAINS.md#target). This replay estimates work under a different evaluation policy. It measures neither elapsed inference time nor money saved on the original experiments.

## How often it helped

We used 542 nonzero checkpoints from 18 training runs, giving 524 adjacent comparisons on the same eight tasks and 13,598 questions. The [input manifests](../results/chain_inputs/) retain the available steps, including two gaps for Falcon 750M seed 2 and an extra step for FineWeb-Pro 1B seed 5. Each policy made 32 randomized passes per run, continuing after blocks. The paired test draws up to 64 questions per active task per round and charges the entire round.

For each training run, divide mean paid scores under shared order by the corresponding fresh-order mean, then subtract from one. The headline gives every training run equal weight. The descriptive 95% interval from 10,000 whole-run bootstrap samples is **13.52% to 14.54%**. These models can share training data and evaluation content. Replaying a chain 32 times does not produce 32 additional training trajectories.

| Training runs | Count | Mean saving vs fresh | 95% descriptive interval |
|---|---:|---:|---:|
| Dolma 1.7 without code | 6 | 13.73% | 13.09% to 14.30% |
| Falcon | 6 | 14.45% | 13.51% to 15.53% |
| FineWeb-Pro | 6 | 13.86% | 13.03% to 14.70% |
| 750M parameters | 9 | 13.37% | 12.86% to 13.91% |
| 1B parameters | 9 | 14.65% | 14.03% to 15.35% |

All [18 runs](../results/chains/runs.csv) and all [576 complete replays](../results/chains/replications.csv) favored shared order. Its narrowest replay win was 5.84% on Dolma 750M seed 14, replay 18. **A single checkpoint can cost more.** At Falcon 750M seed 15, replay 13, step 25,000, fresh cost 6,755 scores and shared cost 9,088. A late stop outweighed the extra overlap.

Using the same run weights, shared order saved 38.69% versus a census and 36.43% versus fully scoring every reference while giving the final candidate away for free. A separate diagnostic asks how cheaply the observed depths could possibly be paired. Sort each task’s 32 depths at each comparison, align equal ranks across neighbors, then sum the larger depth at each interior model and charge the endpoints. This optimistic floor was 139,847,958 scores. The observed shared total was 3.62% above it. The [calculation](../scripts/chain_stats.py) holds the observed depth distributions fixed. A different test can change those distributions, and the favorable matching need not be attainable.

### Does the pairing of random draws matter?

The two methods use different streams. Pairing by repetition index gives 576 wins, but that count could depend on which fresh draw sits next to which shared draw. As an exploratory check, compare every shared draw with every fresh draw **within the same training run**. All 18 × 32² comparisons favor sharing. In all 18 runs even the most expensive shared replay costs less than the cheapest fresh replay. The smallest proportional gap occurs on Falcon 750M seed 15. Shared draw 29 costs 212,560 scores against 222,256 for fresh draw 13, a **4.36%** saving.

These are repeated comparisons of the original draws. They add no new observations. The primary mean of run-level ratios does not use a pairing. Run `python -S scripts/pair_sensitivity.py` or inspect [each run’s extreme pair](../results/chains/pairing.csv).

## One missed regression

A full check blocks when **any task loses more than three percentage points of net accuracy**. Recoveries can offset lost answers. Of 524 comparisons, 122 failed and 402 passed. Each replay contained both kinds. Across 16,768 decisions per policy, the complete suite identified 3,904 failures and 12,864 passes. Every audit reached a decision.

| Replays containing at least one… | Fresh | Shared |
|---|---:|---:|
| False clearance | 0 / 576 | 1 / 576 |
| False block | 0 / 576 | 0 / 576 |
| Wrong decision of either kind | 0 / 576 | 1 / 576 |

On FineWeb-Pro 750M seed 2, replay 11, the shared audit cleared **47,500 → 48,750**. BoolQ was the only failing task. Among the first 192 questions the candidate gained 19 net correct answers. The evidence for clearance reached 6,406 times its starting value, above the required 2,000. Across all 3,270 questions the candidate instead lost 120 net answers, a 3.67-point drop. A loss of 99 suffices to block. Inspect the [three rounds of evidence](../results/chains/miss_evidence.csv), [actual ordered IDs and outcomes](../results/chains/miss_order.csv) and [replay code](../scripts/chain_miss.py).

The [locally recorded design](CHAINS.md) came after the previous study and has no independent timestamp. Its criteria were met. The lower interval endpoint exceeded 5%, every mixture showed positive savings, costs beat the census and each observed chain error frequency was below 2.5%. The error counts alone cannot establish a risk guarantee or distinguish the policies’ error probabilities.

**For this experiment we fixed the chain before sampling.** Under the [stated assumptions](DIFFERENCE.md), each edge has the required marginal random order. Summing its error bound over all planned edges limits the probability of any wrong decision in a fixed chain to 2.5%. Conditioning on earlier transcripts changes what is known about the next order. An adaptive model can copy the exposed prefix and fail on deliberately hidden questions. The [executable counterexample](../tests/test_difference_exact.py) makes the error certain. Use fresh private orders for changes that depend on the transcript. Public seeds are for frozen data. The [follow-up](DECISION-RESULTS.md) extends the bound to challengers chosen using binary verdicts alone. [Restarting after a disclosure](RESTART-PROOF.md) supports more general feedback.

## What if only one set of weights fits?

With one model resident, a cache miss can force two switches in a round. The accounting visits uncached reference items first, then the candidate. Two partial score vectors remain available. For a load price of *p* question scores, compare **paid scores + p × loads** with a full sweep at the same price. A census requires 17,344 loads across the replays. Fresh order required 850,216 and shared order 617,898. The pooled break-even prices against a census are **80.81** and **151.40** scores per extra load, respectively.

### Exploratory follow-up on prefetching

After seeing those costs, we tested buying several rounds of reference answers at a time. At each window boundary only active tasks receive extra reference work. The auditor sees answers only when it requests them. Every unused answer is charged. The initial 64-question row is on demand. Larger windows change how reference work is purchased while the candidate still takes 64 questions per active task.

| Window per task | Paid scores | Unused scores | Loads | Saving vs sweep at p = 250 | Break-even p |
|---|---:|---:|---:|---:|---:|
| 64 | 144,916,974 | 0 | 617,898 | −24.65% | 151.40 |
| 128 | 147,025,344 | 2,108,370 | 340,544 | 3.34% | 274.81 |
| 256 | 151,423,191 | 6,506,217 | 196,684 | 16.48% | 470.73 |
| 512 | 159,036,011 | 14,119,037 | 104,788 | 22.88% | 878.36 |
| 1,024 | 172,526,329 | 27,609,355 | 54,930 | 22.45% | 1,684.60 |
| 2,048 | 212,507,703 | 67,590,729 | 25,556 | 8.86% | 2,841.70 |
| 4,096 | 231,241,193 | 86,324,219 | 17,344 | 1.92% | Equal loads |

At the illustrative price of 250, a 512-question window gave the lowest pooled cost on this grid. At zero it wasted over 14 million scores versus on demand. The largest window covers every task in full and saves only the unasked portion of each final candidate. These scenarios omit actual device transfer, token counts, throughput and latency. Measure those before choosing a deployment policy.

The [scheduler](../scripts/prefetch.py) prices every replay from the recorded stopping depths. It also reruns the 512-question variant through the actual callback for replay zero of every training run and reconciles decisions, depths, loads and charges. Those callbacks read archived answers. See [all windows](../results/chains/windows.csv), [pooled scenarios](../results/chains/capacity.csv) and [synthetic callback checks](../tests/test_prefetch.py).

## Try one chain

From the project root with the package installed, run the [short example](../examples/chain.py).

~~~sh
python examples/chain.py
~~~

For Dolma 1B seed 2, replay zero, the same 27 decisions cost 222,458 scores and 840 loads on demand. Buying eight rounds at a time costs 242,746 scores and 142 loads. The extra 20,288 scores all go unused. The example compares each stopping result, including task depths, across both schedules.

To reproduce the entire [decision ledger](../results/chains/decisions.csv) from the supplied arrays and compare the regenerated tables and explorer with the archive, run [the CPU replay](../chains.sh) in Bash.

~~~sh
bash chains.sh
~~~
