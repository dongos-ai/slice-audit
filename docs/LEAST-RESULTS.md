# What is the price of one group name?

[Try all 32 next reports](../least.html) · [Local design](LEAST.md) · [Proof](LEAST-PROOF.md) · [Implementation](../src/least.py) · [Purchased scores](../results/least/)

With two fixed 256-question batches, disclosing a least represented group costs **4.949 additional answers in expectation** on the 2,048-question example. That cost is minimal among designs that keep the next order uniform given earlier group reports. With actual stopping on the checkpoint archive, releasing only the group name saved a further **0.5425%** over renewing the full coverage plan. The first number is a theorem for a particular sampling problem. The second is a modest measured difference on 18 related workloads.

## A disclosure that survives adaptive model choice

A model chooser can exploit even a [five-bit summary](STRATA.md). Divide one task into 32 groups of 64. Each of 32 possible models misses 62 items in a different group. The first audit compares two perfect models. After it passes, reveal a uniformly chosen least represented group among the first 256 planned slots. The chooser offers the model weak on that group.

| Next order | Expected reuse of 256 | Expected new purchases | What can be released |
|---|---:|---:|---|
| Independent | 32.000000 | 224.000000 | Completed transcript |
| Renew the full group plan | 209.303750 | 46.696250 | Planned label sequence |
| Exchange two labels | 251.051037 | 4.948963 | One planned minimum group index |
| Keep it unchanged | 256.000000 | 0 | Verdict alone |

Each cost concerns a common model with two prespecified equal prefixes and an empty initial cache. If the auditor keeps the entire order after revealing the group, the probability of a false approval is at least **2.724861%**, above the nominal 2.5%. Randomizing the first tie alone leaves this lower bound unchanged.

Instead draw a new label uniformly, allowing the old label to recur. Exchange those names throughout the plan. Keep the old private rank list for each group and carry the new label as the next mark. The marked word has the right distribution even after conditioning on the earlier reports. The [proof](LEAST-PROOF.md) shows why this is sufficient, why a deterministic tie break can fail and why revealing the minimum count would change the problem.

In this constructed menu the first audit cannot err. The second audit now has a false-pass probability between **0.088984% and 1.25%** by a sufficient event and the per-offer bound. These are bounds on the unknown probability. For a general controller seeing only these marks and earlier verdicts the unconditional probability of any wrong verdict is at most 2.5% per run under the stated assumptions.

### A rare first order held fixed

The [interactive replay](../least.html) starts with a deliberately selected order. Group 3 contributes only item 202 at draw 34. Choose the model weak on group 3. Of the 32 possible next reports, the one keeping group 3 in place yields a false clearance at 256. The other 31 lead to correct blocks. This conditional fraction of 1/32 does not estimate the overall error rate. The bound averages over the initial draw too.

## What happened with real stopping times?

For these eight tasks each report contains **five bits per task**, or 40 across the suite. With $N$ items we use 32 consecutive blocks of $\lfloor N/32\rfloor$ and leave the remainder in a separate, immovable group. The group can never be reported. Full word uses the same partition. This is why its bill differs slightly from the [balanced 32-group version](COVERAGE-RESULTS.md). The grouping carries no demographic meaning.

The 518 checkpoints form 500 offers in 18 runs of 750M and 1B models. Each policy has 32 draws per run, or 576 paths. A request is one score for one model on one item. Identical model and item pairs already available on that path are free. We continue after a disagreement. Rejections keep the incumbent.

The bill sums over all paths. Saving is computed **within each run** as one minus its paid count divided by the corresponding Fresh count, then averaged equally over runs. The range and win count compare the 18 run totals. The descriptive 95% intervals use the same 10,000 paired whole-run resamples as the [incumbent study](DECISION-RESULTS.md). They measure sensitivity to the mix of these related runs. Repetitions supply no extra training runs.

| Fresh | 213,122,640 | 65,237,372 | 147,885,268 | 0.00% | — | — | 0 | 1 / 0 | 0 |
| Full word | 213,388,932 | 82,797,625 | 130,591,307 | 11.30% | 9.81% to 12.61% | 2.54% to 16.15% | 18 | 0 / 0 | 0 |
| Exchange | 213,241,240 | 83,382,322 | 129,858,918 | 11.78% | 10.32% to 13.09% | 3.34% to 17.03% | 18 | 0 / 0 | 0 |
| Verdict only | 213,479,008 | 83,510,779 | 129,968,229 | 11.73% | 10.24% to 13.06% | 3.19% to 16.74% | 18 | 0 / 0 | 0 |

The primary contrast uses **Full word** as the denominator. Exchange saved 0.5425% on average, with a paired 95% interval of **0.4315% to 0.6540%** and a range of 0.1576% to 1.0426%. It cost less in all 18 runs. Of the 732,389 fewer scores bought, 147,692 came from fewer requests and 584,697 from extra reuse. No held-out workload was added. The archived models were already fixed, so only the constructed example selects its challenger from an actual disclosure.

Exchange even bought 109,311 fewer scores than the verdict-only policy in aggregate. It requested 237,768 fewer scores and had 128,457 fewer cache hits. Stopping depths changed. A proof for fixed lengths does not rank these adaptive bills. The one Fresh error is the [known BoolQ miss](DECISION-RESULTS.md#an-error-can-disappear-while-its-cost-persists), followed by one comparison to a different incumbent. No final model changed. The absence of observed errors in the other arms is compatible with positive risk.

## Check without downloading models

~~~sh
python -S scripts/least_bound.py
python -S verify_least.py
python -S verify_least.py --exact
~~~

The first command computes exact expectations and enumerates a five-item population with a residual group. The exact archive check reconstructs all 64,000 decisions and purchases. The [study script](../least.sh) regenerates all tables and the interactive replay.
