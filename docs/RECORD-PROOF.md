# How much must an auditor buy before retiring a model?

An accepted model can leave the scorer permanently even when its final hit count is unknown. What matters is whether another correct answer could still raise the **minimum passing count for the next challenger**.

This exploratory extension of the [PEAK design](PEAKS.md) compares two new policies with [Lazy and Commit](PEAK-ONLINE.md). The [implementation](../src/peak.py) uses the same release rule. Record buys the shortest possible prefix on **each model and task** among exact one-visit policies that must be ready to continue. Terminal attains the corresponding minimum when the final offer is known in advance.

## What a visit permits

Start with an empty cache and an accepted initial model. Visit models in introduction order. Close each visit before seeing any answers from the next model, and never reopen it. Within a visit the auditor can interleave tasks, pause a task and return to it. Each task has a fixed item order and fixed batch boundaries. A purchase takes the next whole batch, including a shorter last batch. Charge one per model and item.

Every unseen correctness bit can independently take either value. This describes possible completions of the table and imposes no statistical independence assumption. Only purchased bits reveal answers. Each challenger has a fresh identity. Require the census verdict and, on rejection, the **first failing task** in the prescribed task order. Continue after rejections. Compare methods on the same proposals and answers, fixing any internal choices that must preserve exactness.

Record must support any fresh next offer after closing each visit. Terminal has this obligation after the initial model and every nonfinal offer. Its last verdict ends the run.

## Save the threshold

Work on one task of size $N$ with tolerance $d=\lfloor 3N/100\rfloor$. Write $P$ for the largest true count among accepted models so far. A candidate passes precisely when its count reaches

$$
q=\max(0,P-d).
$$

With $a$ hits and $e$ misses observed, its possible counts are all integers in $[a,b]$, where $b=N-e$. The endpoints come from making the unread tail all wrong or all correct.

1. **Initial model.** Start at $q=0$. Apply the retirement rule below on every task.
2. **Decision.** In task order buy while $a<q\le b$. Clear a task when $a\ge q$. Reject at the first $b<q$, leaving every threshold unchanged. Promote if all tasks clear.
3. **Retirement after acceptance.** On each task keep buying until the prefix is complete or $b\le q+d$. Then store $\max(q,a-d)$. Terminal skips this step only for a promotion on the last scheduled offer.

Indeed, if the true count is $x$, the next threshold is $\max(q,x-d)$. For an unfinished prefix this is constant over $[a,b]$ exactly when $b\le q+d$. Here $q+d=\max(P,d)$ for a challenger and equals $d$ for the initial model. If the old record was below tolerance, its exact value is immaterial. This proves the update and, by induction, the census path.

## Why each purchase is necessary

Take any exact competitor with the same visit restrictions. Fix its observations through the close of a visit. Two tables agreeing on those observations produce the same requests and reports up to that point. A previously announced promotion cannot serve as extra evidence about an unread bit. If some completion would overturn that promotion, the earlier announcement was already invalid.

**Decision work.** Hold every older answer at its actual value, including any unread tails. This fixes an actual threshold even if the competitor is uncertain about the prior peak. Consider a task up to and including the first census failure, or any task on a promotion. All earlier tasks pass. If the competitor leaves $a<q\le b$, keep the other tasks fixed and change only this unread tail. All misses make this task the first failure. All hits move the first failure later or give a promotion. The required replies differ. Thus the competitor must buy at least to the first decisive batch boundary on each such task. Later tasks on a rejection cost Record and Terminal zero.

**Readiness for another offer.** After any visit that must support continuation, every completion must give the same clipped threshold on each task. Otherwise take two completions with thresholds $q_1<q_2$ on one task. Append the same fresh model to both tables, with exactly $q_1$ hits there and perfect scores everywhere else. It ships in the first world and fails in the second. No earlier task can block this comparison. Even reading the entire new model cannot distinguish the worlds, and all previous visits are closed.

Now consider an accepted model with an unfinished prefix and $b>q+d$. Again fix all older answers at their actual values. On the initial model use $q=0$. Both tail completions must preserve acceptance, but

$$
\max(q,a-d)<\max(q,b-d).
$$

The fresh-model argument forbids retirement at this depth. It works even when several older accepted counts remain unknown. It requires only one further offer. On the known last offer the decision argument still applies, but there is no further threshold to establish.

The competitor must therefore reach both required boundaries on every accepted task. Once reached, each condition persists as the prefix grows. Record stops at their first common boundary. Terminal stops at the decision boundary on the final offer. This proves componentwise minimality, including the initial model, without assuming that competitors use the same internal task traversal.

## Where Lazy fits

After **each completed offer**, the cumulative sets of purchased model-item pairs on a common run satisfy

$$
\mathrm{Lazy}\subseteq\mathrm{Terminal}\subseteq\mathrm{Record}\subseteq\mathrm{Commit}.
$$

Terminal omits only final cleanup. Commit uses the same decision boundaries and finishes every accepted model. The first inclusion needs more care because Lazy may return to an earlier model.

- **Current challenger.** Let $L,U$ be Lazy's lower and upper bounds on the passing count, clipped at zero. Then $L\le q\le U$. Lazy buys a challenger batch only at $a<L$ and $b\ge U$. Hence $a<q\le b$, so the one-visit decision also needs that batch. Exactness gives the same first failing task.
- **Older accepted model.** Suppose Lazy would buy another batch after reaching the depth where Terminal retired this model unfinished. A later offer exists, so retirement included cleanup. Write $H=q+d$ using the threshold **before** this model's acceptance. Its upper count is at most $H$. To buy again, this model must lead in upper count while the passing threshold is unresolved. If $H=d$, such a lead fixes the threshold at zero. If $H>d$, an earlier accepted model has true count $H$, so its upper count is at least $H$ forever. The retired model can at most tie that leader. If the earlier holder is complete, a tie already fixes the peak. If unfinished, it wins Lazy's earliest-acceptance tie break. Either way Lazy cannot cross the retirement boundary.

### All three inclusions can be strict at once

Take one task of 34 items, tolerance one and batch size three. The last batch has one item. Initial A misses every item. B gets the first 30 right and misses four. C gets all 34 right. Both challengers ship. The cumulative depths after C are

| Policy | A | B | C | Paid |
|---|---:|---:|---:|---:|
| Lazy | 33 | 33 | 30 | 96 |
| Terminal | 33 | 34 | 30 | 97 |
| Record | 33 | 34 | 34 | 101 |
| Commit | 34 | 34 | 34 | 102 |

After 33 misses A cannot raise the threshold above zero. Lazy ships B unread. While testing C, Lazy alternates between B and C through 30 hits each. Three further misses on B bring its upper count to 31, enough to clear C. The one-visit policies must settle B before seeing C, which takes the last item. C needs 29 hits to pass, reached at depth 30. Record finishes C to support another offer.

## Scope

Visit order matters. With one item and zero tolerance, a perfect challenger proves promotion and sets the maximum possible record without revealing the initial bit. A policy allowed to inspect the challenger first could skip the initial purchase on that path. Requiring only a binary verdict can also change the lower bound because a later blocker may suffice. The [offline certificate](PEAK-PROOF.md) allows different queries and uses the completed table.

Inclusion concerns cumulative purchases. Lazy can shift costs between offers and require extra model switches. A chooser reacting to different work logs can supply different models. These results concern exact decisions on a fixed suite and give no wall-time or generalization guarantee.
