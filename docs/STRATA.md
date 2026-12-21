# The least sampled group is enough

**A five-bit coverage summary can push the chance of a false pass above 2.5%.** Even when the second audit sees an error, it can still approve the wrong model. This example uses the same paired test and population as the [decision feedback proof](FEEDBACK.md). [Replay it](../feedback.html) or [check the exact arithmetic](../scripts/five_bits.py).

## One ordinary summary

Use one task with 2,048 questions. Divide the IDs into 32 consecutive groups of 64 before any sampling. Fix a menu of 32 models. Model $j$ misses the first 62 IDs of group $j$ and answers all other questions correctly. Every menu entry loses more than three percentage points against a perfect reference. A census must block every one.

Compare two perfect models first. The [integer test](DIFFERENCE.md) passes at 256 draws for every order. Send the index of the group with the fewest sampled items, breaking ties by smallest index. The receiver gets neither the count nor any question IDs. Select the corresponding model, then rerun the test against the perfect reference on the same order. Both audits use batches of 64 and denominator 80.

## Count the selected errors

Write $M$ for the smallest sampled count. Every subset of 256 items is equally likely. To have $M\ge m$ each group must contribute at least $m$ items. Therefore

$$
T_m=\Pr(M\ge m)=
\frac{[z^{256}]\left(\sum_{j=m}^{64}\binom{64}{j}z^j\right)^{32}}
{\binom{2048}{256}}.
$$

The coefficient counts subsets by multiplying the 32 group polynomials. Powers above 256 may be dropped at each multiplication.

Conditional on all group counts, the chosen index is fixed. The sampled subset inside that group is still uniform, as are its positions in the random order. This remains true for the within-group offsets and positions when conditioning only on $M=m$. Tie breaking favors small group indices but never examines individual questions or their order. Of the selected group’s 64 items, two are correct. The probabilities of zero or exactly one observed loss in the first 256 draws are

$$
z_m=\frac{\binom{2}{m}}{\binom{64}{m}},\qquad
o_m=\frac{62\binom{2}{m-1}}{\binom{64}{m}},
$$

with out-of-range binomial coefficients equal to zero.

## Count paths with a loss

Zero observed losses repeat the first pass. With exactly one observed loss its position is uniform among the 256 draws. For each possible position the [script](../scripts/five_bits.py) evaluates the two stakes at each batch start and floors the clearing wealth after every draw. The blocking stake stays zero and neither count bound decides through draw 320. The threshold is $80\times 2^{40}=87{,}960{,}930{,}222{,}080$.

| Loss position | Further condition after draw 256 | First pass | Minimum wealth at that pass |
| --- | --- | ---: | ---: |
| 1–64 | None | 256 | 103,968,827,334,195 |
| 65–256 | No losses during draws 257–320 | 320 | 268,750,897,365,636 |

After the first 256 draws with one loss, 61 errors remain in 1,792 items. The model is already fixed and the unseen suffix is uniformly ordered. The conditional probability of covering either row is exactly

$$
q=\frac14+\frac34\frac{\binom{1731}{64}}{\binom{1792}{64}}
\approx0.328487113.
$$

Combining the disjoint sufficient events gives

$$
\Pr(\text{false pass})\ \ge\
\sum_{m=0}^{3}(T_m-T_{m+1})(z_m+q\,o_m)
\approx0.027248614218>1/40.
$$

For $m\ge4$ at least two losses are observed. Those paths contribute nothing to this lower bound. The calculation does not assert that they always block. The [six-bit upper bound](FEEDBACK.md#seven-bits-for-a-fixed-menu) concerns only prefixes with **zero** observed losses. Counting paths with one loss explains why this smaller message can still exceed the budget.

## What the example establishes

These are constructed answer sets on a fixed suite. The result concerns one specific summary, with no claim that five bits are necessary. If one such index is permitted after the first decision, the [continuation bound](FEEDBACK.md#one-additional-message-after-the-first-verdict) restores the family guarantee using denominator $80\times32=2560$ for the second comparison. The counterexample keeps the unadjusted threshold. An eleven-bit allowance in this two-offer example would give 163,840. The [cost study](DECISION-RESULTS.md) used the actual number of offers $E$ in each training run, giving $40E\times 2048$ after the first verdict. It sent no message. [An independent restart](RESTART-PROOF.md) at that boundary would permit a full report.

~~~sh
python -S scripts/five_bits.py
python -m unittest discover -s tests -p "test_five_bits.py" -v
~~~

The [tests](../tests/test_five_bits.py) enumerate small samples, check every single-loss position against the actual paired auditor, and replay two selected orders. Seed 327 sees question 202 at draw 34 and passes at 256. Seed 101 sees question 986 at draw 124 and passes at 320. The probability calculation uses neither seed.
