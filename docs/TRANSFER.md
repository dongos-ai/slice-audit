# External check on language model outputs

Plan recorded after reading the public dataset card and its aggregate accuracies, before retrieving item-level outcomes. This is a descriptive stress test, separate from the 64-update MiniLM experiment. We are replaying third-party correctness labels. No provider is queried.

Use the [Kensho WILD response matrix](https://huggingface.co/datasets/kensho/WILD) at revision fe90808058cbfe6748ce6d17f1af8e3bc087a681. Use only model IDs, benchmark and subtask names, item IDs, correctness bits and token counts. The eight groups are ARC Challenge, ARC Easy, BoolQ, CommonsenseQA, GSM8K, HellaSwag, PIQA and WinoGrande. Within each task keep the common set of unambiguous item identities across the full panel. Exclude repeated identities in any chosen model, count exclusions, fail if a group has fewer than 200 retained items, and disclose missing token counts.

Replay these directed comparisons as hypothetical migrations, without assuming that the new model is a direct training descendant or that provider releases used this evaluation.

1. Claude 3 Haiku to Claude 3.5 Haiku
2. Claude 3 Sonnet to Claude 3.5 Sonnet
3. GPT-4o to GPT-4.1
4. GPT-4o mini to GPT-4.1 mini
5. GPT-4.1 to GPT-4.1 mini
6. Qwen2 7B to Qwen2.5 7B Instruct
7. Qwen2 72B to Qwen2.5 72B Instruct
8. OLMo 7B Instruct to OLMo 2 7B Instruct
9. Yi 34B Chat to Yi 1.5 34B Chat
10. Mixtral 8×7B Instruct to Mistral Small Instruct 2409

Since WILD provides correctness labels without reference logits, rank by the number of errors on each item among six fixed, disjoint models. Use Llama 3.1 8B and 70B, Microsoft Phi-4, Nova Lite, Nova Pro, and Aya Expanse 8B. Break ties by sorted identity. The score is an expensive prior when these data are not already cached. Report that upfront cost and any break-even point.

Hold the 5% threshold, 128-row screen, 30% trigger, single-locale pursuit, 512 extra rows and all error spending fixed. Use 128 audit repeats per migration with seeds 550000+1000×pair+repeat. Compare to uniform exact auditing and full census. Report both candidate-row counts and recorded input plus output token counts, including the paid-for probe. Include identity migrations as negative controls separately. Do not infer operational failure rates, provider quality, monetary cost or end-to-end inference speed from these logs.
