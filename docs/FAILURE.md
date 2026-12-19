# The update that slipped through

**Update 20** was fine-tuned on a Hindi-heavy mixture. The share of correct answers across all eight locales increased from 76.95% to 77.41%. It repaired 667 errors and introduced 564. On Korean, it broke 104 of 1,994 previously correct requests. The first blocking count was 100. This is a test-set observation, not evidence about Korean users at large or proof that the language mixture caused the change.

## Two samples of the same fixed model

| Measurement | Repeat 0 | Repeat 3 |
|---|---:|---:|
| Actual Korean failures | 104 | 104 |
| Korean failures in 128 targeted rows | 42 | 42 |
| Candidate requests across all groups | 6,016 | 5,888 |
| Final decision | Block | **Incorrectly clear** |

In repeat 3 the screen left 1,866 Korean requests. Another 58 failures would suffice to block. There were actually 62. After random draws of 128, 256 and 512 the cumulative hit counts were 3, 4 and 7. In the boundary case of 58 failures, the probability of at most seven in a uniform sample of 512 is 0.00370325. That fell below the 0.00416667 spending limit. The procedure cleared the locale.

The random sample need not be representative in every run. This run is an observed error under a finite risk budget. It is not corrected by replaying different seeds until a desired answer appears. If even one missed regression is intolerable, require a census to clear an update. Early deterministic blocks still save work in that setting.

## Concrete losses

These are labeled MASSIVE 1.1 examples under [CC BY 4.0](DATA.md). English glosses explain the Korean requests. The reference predicted the correct intent in both cases.

| Korean ID | Request | Previously correct | New prediction |
|---|---|---|---|
| 964 | 더 어두운 조명 원해 · I want dimmer lights | Dim the lights | Brighten the lights |
| 1715 | 오십 퍼센트로 볼륨 낮춰줘 · Lower the volume to 50% | Turn volume down | Turn volume up |

Both runs inspected 964. Only repeat 0 inspected 1715. This does not make one utterance decisive. The rule aggregates all reference-correct examples for a locale and cannot distinguish severity. Under a product policy where a particular direction reversal is intolerable, that case belongs in a mandatory regression suite. The audit's statistical criterion cannot replace such requirements.

Use `python demo.py` for the arithmetic, [misses.json](../results/misses.json) for the exact trajectory and [the interactive view](../index.html) to compare both runs.
