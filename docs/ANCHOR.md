# Does the cheapest pairwise exchange stay cheap for a returning incumbent?

Exploratory extension recorded locally on December 20 before the new replays. The [incumbent panel](DECISIONS.md), the [minimum-group study](LEAST.md), the printed results and all its proposed changes are already known. This reuses previously seen model responses. There are no additional offers, retuned thresholds or public timestamp. All earlier experiments stand.

## Change one thing

Keep the same groups, prefix of 256 per task, seeds, hidden state, one reported minimizer per task per offer, tie rule, fixed feedback, scoring failure rule, attempts and release decision as in the minimum-group study. Initially save the first marked order. On each subsequent comparison use a new uniform group name as before, but exchange it with the mark on the **incumbent's first order**. Retain that first order until a promotion. On promotion save the candidate’s order and mark from the comparison it just passed. Each task has its own plan. Do not expose whether a cache hit occurred or which IDs were involved in a purchase.

## Tests

Can this protect the same 2.5% run budget under adaptive model selection? Can it attain the smallest expected union of **any prespecified number** of equal prefixes of one recurring model? For the cost question require an initially empty cache, no other purchases, a uniform order conditional on earlier reported marks, uniform tie breaking in law given the current word and previous marks, and the same minimum eligible count across all prefixes. Keep the roles and prefix lengths fixed without conditioning on the model remaining eligible. Compare the price to exchanging labels on the immediately previous order. Look for a strict separation and show the limitation when the counts or stop depths change.

Compute exact expected additional questions on the 32 by 64 example for 1, 2, 3, 4, 8, 16, 32, 64 and 128 prefixes of 256, plus the limiting price. Check small cases by enumeration, including ties and residual groups. Check private and reproducible API paths. No optimality claim over arbitrary disclosures or stopping rules.

## Replay

Evaluate all 18 training runs, 518 checkpoints and 500 offers of the existing incumbent panel with the 32 paired repetitions. Use the same fresh, verdict-only and successive exchange controls. Reconcile the controls with their original paths. The new policy has identical disclosures to successive exchange, so an archived sequence can estimate the price of permitting these messages. Only the constructed examples have model selection reacting to a message.

The primary comparison is one minus the total bill with the incumbent's first order divided by the total bill with successive exchanges, calculated per training run then equally averaged. Use the same 10,000 whole-run bootstrap resamples for a descriptive interval. Show the number of runs favoring each side, requests before cache credit, total payments and actual wrong decisions. Retain one record per offer including reference, challenger, stopping depths and misses. Rebuild every order and charge independently of the live library. Look for a mechanism by separating the cost of the union at the recorded depths from changes in when an audit stops. Report a loss, a tie or inconsistent direction as observed. No population inference, production speed or additional claim on the old holdouts.
