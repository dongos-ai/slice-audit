# What must a release auditor buy in one visit per model?

Exploratory extension to the [task-peak study](PEAKS.md). The development comparison, including its high switch count, is known. The additional mixtures have already been acquired for the original peak study. Both panels are reused here. There is no new holdout, public timestamp, speed claim or change to that study.

## Problem and fixed choices

Keep the censused rule, initial acceptance, first failing task, task order, 64-item batches, final short batch and immutable model-by-item answers. A release team can keep arbitrary counts and scores. A model loses access to its unpurchased answers once the auditor leaves it. The auditor may pause between tasks and finish the same model before eviction. Each new challenger has a fresh identity. Require correct decisions for any finite continuation under any completion of all unseen answers.

The initial model and every promotion establish the integer hurdle for the next challenger on task $t$,

$$
H_t=\max(0, \max_{a\text{ accepted}} c_{a,t}-\lfloor 0.03N_t\rfloor).
$$

While scoring one challenger, stop a task on enough hits to pass or too many misses to recover. Report the first failing task and stop the offer immediately on failure.

- **Record** finishes work on a promotion only until every next hurdle is forced. It must be ready for another offer even at the last recorded step.
- **Terminal** has advance notice that the final comparison will be the last and omits only the final cleanup.
- **Commit** finishes every promotion. **Lazy** may reopen older models. Rerun neither selection nor inference to favor a new rule.

Prove the minimum number of purchases on each model and task for the two one-visit requirements, or exhibit a counterexample. Verify these minima independently using archived hit and miss positions. Check the entire prefix relationship among all four policies at every completed offer. The primary unit is a model and item pair. A model switch is a change of identity between consecutive scorer calls. The first model starts for free. No part of this comparison changes the recorded responses.

## How much is a revisit worth?

For each original panel and its two sensitivity configurations, give pooled bills, switch counts, savings run by run and the effect of a known end. Use the same trajectories across comparisons. Evaluate the hypothetical linear cost

$$
\text{purchases} + \lambda\,\text{switches}, \quad \lambda\ge 0.
$$

Report the exact pooled break-even switch price in units of questions when defined, including the zero and tie cases. Also check the number of runs on each side at $\lambda=0,1,10,100$ and the price that would make reopening unprofitable on every run. The first visit would add the same cost in all four policies when every method visits at least one model. This accounting assumes one active model, a constant switch price and equal unit scoring costs. It does not price batching, model coexistence, reloading weights, memory bandwidth, disk caching or duration. Do not infer a deployment win from it.

These comparisons give more weight to a longer trajectory when pricing all calls together. The equally weighted Lazy versus Commit criterion in the original peak study is unchanged. Treat small apparent improvements skeptically even if every finite proof passes.
