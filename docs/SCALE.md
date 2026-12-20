# Can a smaller model replace the scored reference?

Local exploratory extension recorded before evaluating the five new model exports. The [earlier comparisons](ARC.md) all passed on net accuracy. We know those responses and the two-task rule. This follow-up uses the same questions to examine actual replacement candidates. It is a separate test of a different workload. It does not add failing examples to the earlier experiment.

## Decision and scope

Keep the existing, fully scored Pythia-2.8B reference at step 143,000. Evaluate the five smaller non-deduplicated Pythia releases [70M](https://huggingface.co/EleutherAI/pythia-70m), [160M](https://huggingface.co/EleutherAI/pythia-160m), [410M](https://huggingface.co/EleutherAI/pythia-410m), [1B](https://huggingface.co/EleutherAI/pythia-1b) and [1.4B](https://huggingface.co/EleutherAI/pythia-1.4b). Use the publisher's safetensors exports from the pinned revisions labeled step143000. The six pinned weight files contain FP32 tensors. Verify each learned tensor in the resident FP16 model against an independent cast from its file. Compare **these artifacts**. File labels do not prove training history. No model is trained or tuned. Do not substitute models after seeing the answers.

The decision is the smallest acceptable candidate by this fixed size ordering, reverting to the reference if none qualifies. Test all five regardless of earlier outcomes. Candidate mistakes must not exceed the incumbent's by more than 35 questions on the 1,172 ARC-Challenge items or 71 on the 2,376 ARC-Easy items. This is the existing floor-of-three-points rule. A smaller published size need not imply lower serving cost. Only the two fixed ARC tasks are covered.

For each of the two audit methods, one screen of five candidates spends at most 1/200 per candidate and 1/40 for any disagreement within that screen under fresh private uniform draws. Use the scored-reference [AuditPlan](../src/session.py), batch size 64, attempts five, methods uniform and routed. No risk guarantee is claimed over repeated screens, across the two methods or conditional on selecting a replacement.

## Measurements

Use the same fixed question order, prompt, per-character likelihood normalization, harness, FP16 weights, within-question batching and CUDA synchronization as the corrected reference. Refuse a mismatch in item identity, answer labels or choice counts. Check twelve evenly spaced questions per candidate by independent teacher forcing under the existing tolerance. Record a census independently of the timed trials. Retain the predictions and raw likelihoods with answer lengths so an independent reader can check normalization and tie handling. Publish no model weights or prompts.

Time once the model is resident. Each timed trial starts with an empty candidate-answer cache. Include the policy, tokenization, choice scoring and decision. Exclude file validation, model loading and comparison against the independent census. Each model has three cycles of three trials, in order census–uniform–routed, uniform–routed–census, routed–census–uniform. No reuse across trials. Score all requested IDs with the actual model. Log each request and prediction. Check every one against the independent census after timing. Technical failures invalidate the affected trial. Preserve the failure and rerun the same design.

For size index $i$ starting at zero, use seed $156000+100i+r$ at repetition $r$. The timed draws are 0 through 2. Also replay 0 through 31 from the recorded census and report every method's errors and bill, including the choice of replacement for each draw. These repetitions share the same five candidates.

## Report even if unfavorable

Primary time comparison is the median over three repetitions of one minus the total routed time divided by the total uniform time over all five candidates. Also compare each against the exhaustive sweep. Show all individual measurements, both task scores, paid questions, choice counts and decision mistakes. Call one method consistently faster on this screen only if the total falls in all three paired comparisons and every prediction agrees with the census. Report results separately for passing and failing candidates wherever such groups exist. Show how close each result comes to the decision boundary. No inference about model populations, training changes, private datasets, general safety or a commercial deployment.
