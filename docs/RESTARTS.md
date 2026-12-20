# Can the auditor disclose everything between groups of offers?

This is an exploratory extension after observing [the incumbent results](DECISIONS.md) and [the five-bit example](STRATA.md). The panel, answer arrays, earlier realized paths and estimates are already visible. Record these contrasts before computing them. No new holdout or external timestamp is claimed.

## Procedure

Allow a full disclosure of all completed queries and evidence at prespecified boundaries between offers. Within each group of offers, choose new models based on earlier verdicts alone, in addition to whatever the previous groups disclosed. Draw a **new, independent order for each task at the start of a group**. Retain the surviving model and its purchased answers. This is a statistical reset, with no cache flush and no new error budget. Each offer keeps the full-run denominator 40E. Here E is the number of offers in the entire run. The live incumbent advances only when its challenger passes.

The choice of a new challenger may react arbitrarily to the completed groups. Scores must remain fixed per model and item, and the new orders must be hidden from all model choices within the current group. A disclosure cannot be used to change the answers of an existing model, nor can it include future orders. With an early abort, count the attempt and issue no approval. This experiment models the **cost of permission to disclose**. The challenger schedule itself is unchanged. It measures no adaptive improvement in models.

## Study on the same 18 training runs

Use all 518 nonzero checkpoints, 500 offers, eight tasks, 32 draws per run, rule and original paths from the [earlier comparison](DECISIONS.md). Run every policy to the end, including paths after errors. Cover all of these release schedules.

| Policy | Permitted disclosures before the last verdict | Order on each task |
|---|---|---|
| Fresh | After every offer | Original fresh order of that offer |
| Pairs | Every two offers | Fresh order of the first offer in each group |
| Fours | Every four offers | Same convention |
| Eights | Every eight offers | Same convention |
| Once | Only after the first offer | Fresh order at offer zero, then the original shared order |
| Shared | Verdicts only until the end | Original shared order throughout |
| Limited | One message of at most eleven bits after the first verdict | Original shared order with the higher denominator after the first offer |

Allow a shorter final group. Use the exact original public seed mapping on these immutable matrices. For the once-only contrast, fixing every order after the first offer to the original shared draw helps separate a lost cache overlap from a lucky second draw. Limited pays for 2,048 possible messages. No policy actually sends selection information to the model archive.

Make the primary comparison between **Once**, **Limited** and **Fresh**. Also quantify the cost of restarting more often. Pay for all questions requested, including all tasks in a final round, and credit only exact model-item matches. Match the three existing policies to their recorded bills and verdicts. For each policy report actual paid scores, reuse, errors and final checkpoint disagreement with the census path. Average each run's fractional saving over Fresh with an equal weight per run, using the same 10,000 whole-run bootstrap draws as before. Also report how many runs benefited and the range. Report every result even if refreshing is more expensive than the limited-signal protection. There is no new pass/fail rule.

The goal is a practical alternative when a reviewer needs the transcript. The runtime depends on the scoring system. This experiment estimates counts from recorded item responses.
