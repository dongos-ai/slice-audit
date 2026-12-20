# SCALE timing correction before the first candidate

Recorded locally on 20 December 2026, before evaluating any of the five smaller exports. The [design](SCALE.md) and [model manifest](scale.json) retain their [original hashes](SCALE.sha256). This note explains how the implementation enforces the design's ban on reuse across trials.

The uniform and routed audits use paired draws. When they visit the same state, the second audit could reuse the first audit's statistical calculations even with an empty answer cache. Uniform runs immediately before routed in two of the three cycles. Rotating the first method alone would leave that advantage uneven.

[The timing driver](../scripts/scale.py) now clears the decision, prior support and likelihood caches in [profile.py](../src/profile.py) before **every** timed trial, including the census. It also clears the [tail probability cache](../src/bounds.py) as a precaution, although these audits use the profile test. All resets precede the clock. Each trial pays for its own first calculation and may reuse it within the trial. A [regression test](../tests/test_scale.py) primes all four caches and checks that each is empty at the first clock read in all nine trial positions.

The model, tokenizer, CUDA runtime and memory allocator stay resident after the independent census. A fresh reader scores each requested question during the timed interval. Model key/value caching and harness logits caching remain disabled. The clock measures a resident model, with no claim of a cold runtime or isolated hardware. The questions, rule, seed schedule, trial order and time comparisons are unchanged.

## Compare two live runs

Two different wrong answers can yield identical audit decisions and charges. The live branch of [scale.sh](../scale.sh) therefore checks the actual answer IDs as well as the screen table. To compare two complete results directories offline, run the following from the repository root.

```sh
python -S scripts/scale_compare.py results /path/to/rerun
```

Each root needs its own `arc/` and `scale/` records. The [comparison](../scripts/scale_compare.py) checks each archive independently, including length normalization and within-run agreement with the incumbent environment. It then requires matching reference inputs and answers, candidate revisions and recorded FP16 parameter digests, ARC fingerprints, choice lengths, winning answers, trial and request order, batch boundaries, charged counts, verdicts and screen tables. Run `python -S verify_scale.py /path/to/rerun --exact` for the independent reconstruction of all stopping paths.

The two runs may differ in raw likelihoods, timings, memory or hardware. The offline check can compare the recorded weight digests but cannot inspect the original resident models or establish independent execution.
