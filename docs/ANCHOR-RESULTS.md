# Should the reference keep the first question order?

[Design](ANCHOR.md) · [Derivation](ANCHOR-PROOF.md) · [Variable minima](ANCHOR-MENU.md) · [Try the four offers](../least.html#repeat) · [Raw results](../results/anchor/paths.csv)

**The first plan wins in the fixed-depth calculation. On real stopping paths the result is inconclusive.** The equally weighted saving was 0.0282%, with a descriptive interval from −0.0896% to +0.1270%. Adding all charges instead gives the opposite sign. Starting from the first plan cost 17,256 more answers in 129.9 million. Both exchanges agreed with every census verdict on this panel.

## Paying for one model at a fixed depth

Start empty, pay for each distinct item once, take 256 of 2,048 each time, with 32 eligible groups of 64. Report one least represented group, breaking ties uniformly. **Previous** swaps the old and new names on the last used plan. **First** always exchanges on the first plan for this model. Within-group item order stays private. The report concerns a predetermined prefix. No other purchases enter this calculation.

| Prefixes | Previous | First | Without a fixed minimum, lower | Without a fixed minimum, upper |
|---:|---:|---:|---:|---:|
| 1 | 256.000000 | 256.000000 | 256.000000 | 256.000000 |
| 2 | 260.948963 | 260.948963 | 260.948962 | 260.948963 |
| 3 | 262.385661 | 262.385661 | 261.103617 | 262.385662 |
| 4 | 263.712601 | 263.136027 | 261.376979 | 263.136027 |
| 8 | 268.824039 | 264.493133 | 262.507331 | 264.493133 |
| 16 | 278.222372 | 265.477631 | 263.345862 | 265.439612 |
| 32 | 294.235962 | 266.185795 | 263.954004 | 265.984242 |
| 64 | 318.179436 | 266.617199 | 264.325294 | 266.277454 |
| 128 | 347.785436 | 266.783717 | 264.468685 | 266.375823 |
| Limit | 443.456388 | 266.806975 | 264.488715 | 266.388800 |

Expected **total distinct items**, including the first 256. The two named policies use exact combinatorial averages rounded to six decimals. The last two columns bound the minimum over a larger class, rounded outward. At two prefixes the bounds coincide before rounding. Every order must be uniform given earlier marks and each mark uniform on minimizers given the word and earlier marks. The last two columns allow the minimum count to vary across samples.

The two exchange policies agree in expected cost through three prefixes. At four, the previous plan can require a purchase the first plan always avoids in the six-item example. At 128 prefixes, keeping the first plan saves about 81 distinct answers per model in expectation. The difference persists because the previous plan can eventually grow **every** queue to the largest initial count. Under the first plan only the first marked queue can grow.

The fixed-minimum optimum does not survive a change in assumptions. The [menu construction](ANCHOR-MENU.md) mixes two different sorted count profiles while preserving the required marked sample law. In the 32-group example it assigns menus probability 0.446054 in the limit. The rest uses the original exchange. It saves another 0.418175 expected answers. That small improvement is enough to rule out an unrestricted optimality claim. On three groups of two, three prefixes of four have an exact unrestricted optimum of **212/45** distinct items versus **24/5** for the original plan. [Check the finite proof](../scripts/anchor_exception.py).

## What happened with real stops?

The [incumbent study](DECISION-RESULTS.md) defines the panel. All 18 training runs, 518 checkpoints, 500 offers and 32 repetitions come from the existing experiment. The model files and responses have already been seen in the earlier comparisons. Every completed offer exposes the same type of report under both exchanges. A rejection keeps the reference and its stored plan. A promotion saves the order in which the new reference first appeared as challenger, including unasked positions. The other controls use fresh questions or share the order with only verdicts visible.

| Strategy | Requested | Paid | Minimum at recorded depths | Extra | False passes | False blocks |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 213,122,640 | 147,885,268 | 129,191,287 | 18,693,981 | 1 | 0 |
| Previous | 213,241,240 | 129,858,918 | 129,793,348 | 65,570 | 0 | 0 |
| First | 213,296,918 | 129,876,174 | 129,812,817 | 63,357 | 0 | 0 |
| Verdicts only | 213,479,008 | 129,968,229 | 129,968,229 | 0 | 0 | 0 |

Each row covers 16,000 offers. No error changed a final selection. Verdicts only reports less information. Its perfectly nested item requests minimize the bill at those depths, yet the test happened to ask for more answers. A fixed-depth inequality does not compare these random stopping paths.

The primary statistic sums over the 32 draws within each training run, divides First by Previous, subtracts from one, then weights runs equally. First won 11, tied one and lost six. Run effects ranged from −0.74141% to +0.47287%. Ten thousand resamples of whole training runs gave a descriptive 95% interval of [−0.089559%, +0.126996%] around +0.028248%. The pooled ratio gives more weight to expensive runs. It shows a **0.01329% increase**. The differing signs are one reason to keep the prespecified comparison separate.

## Which part came from the order?

At each model and task take the largest recorded depth across all appearances. Their sum is an unavoidable bill for those particular depths. Every extra item indicates a failure of full nesting. That identity separates the effects of stopping and overlap for each method individually. It does not hold the sequence of depths fixed across methods.

As an additional diagnostic, [reprice](../scripts/anchor_cross.py) both exchange rules under each of the two recorded paths. Fix all choices, promotions and stopping depths on the selected path. A paid cache for a model needs exactly the maximum count for each task and group over all prefixes requested of that model. Sum over the private queues. This recovers both observed bills. The off-diagonal entries are accounting comparisons. A live evaluation could have stopped at another point or chosen another model.

| Stopping depths taken from | Price with Previous | Price with First |
|---|---:|---:|
| Previous | 129,858,918 | 129,857,150 |
| First | 129,877,927 | 129,876,174 |

At either set of frozen depths, First saved fewer than 1,800 answers. Average the two orders of switching rules. A 1,760.5-answer benefit from overlap was more than offset by a 19,016.5-answer increase from changing depths. For the primary mean of ratios these components were +0.001286% and +0.026962% respectively. They measure different quantities from the within-method comparison to complete nesting above.

All 576 pairs of verdict paths agreed. Full group orders differed on 13,664 of 16,000 offers, even though the chooser saw the same type of message. Depths differed on 12,562 offers and bills on 12,980. A change in order can also be inherited when a model is promoted.

## Which uses can systematically change the bill?

| Use of model | Appearances | Paid with Previous | Paid with First | Difference in requests, Previous − First | Difference in hits, First − Previous | Savings |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 16,576 | 109,799,760 | 109,827,599 | −27,839 | 0 | −27,839 |
| 2 | 10,304 | 17,990,804 | 17,977,269 | +50,150 | −36,615 | +13,535 |
| 3 or later | 5,120 | 2,068,354 | 2,071,306 | −77,989 | +75,037 | −2,952 |

The [use-count identity](ANCHOR-USES.md) applies to an additive expectation with census promotions and ideal draws. The first two uses contribute **zero in expectation**. The difference in expected hits from later uses determines the entire expected saving. That fact does not set the realized first two rows to zero, and it does not apply to a mean of ratios. On these draws the observed extra 75,037 hits in the third row came with 77,989 extra requests. Only 2,208 of 16,576 model appearances counted once per draw reached a third use. The forced and recorded promotion paths coincided on all draws for both exchanges.

The panel measures the cost of allowing this much feedback. Its candidate list does not react to the reported names. The [five-bit example](STRATA.md) actually chooses a candidate from the report. Nothing here estimates the response of a real model developer, the merits of the three-point rule or wall time.

## Reproduce

Use the standard library from the repository root. The last command reconstructs the marks, decisions, cache hits and scores independently of the live implementation. The first four include the price of all 128 prefixes and the limit, without sampling any model.

~~~sh
python -S scripts/anchor_price.py
python -S scripts/anchor_floor.py
python -S scripts/anchor_exception.py
python -S scripts/anchor_menu.py --exact
python -S scripts/anchor_draw.py --small --turns 5 --seed 7
python -S scripts/anchor_uses.py
python -S scripts/anchor_cross.py
python -S verify_anchor.py --exact
~~~

For a fresh replay using the public Python interface see [the verification guide](VERIFICATION-V2.md). The [private receipt example](../examples/receipt.py) retains the entire initial permutation and mark history so the auditor can check a report even if the task stopped before position 256.
