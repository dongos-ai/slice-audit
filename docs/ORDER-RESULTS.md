# The price of naming the first failure

[Design](PRICE-OF-ORDER.md) · [Eight-answer example and proof](ORDER-PROOF.md) · [Arbitrary-bit recurrence](FIRST-BITS-PROOF.md) · [Verify](../verify_order.py) · [Try fitting an order](INTEGRATE.md#fit-a-fixed-order-for-record)

**A better online policy has little room left under this particular contract.** On the 17 additional [peak trajectories](PEAK-RESULTS.md), Lazy spent 6,152,777 model–question pairs. The best possible batch-prefix proof with full hindsight cost 6,111,978. Even a perfect improvement in query selection could remove at most **40,799 answers** (about 0.663% of that bill) if it has to prove the same first failure on the same ordered tasks and items.

Changing the task priority had a much larger effect. Visiting the largest task first and reversing the others removed 799,069 purchases, or **12.99%**, with the same ship or block decisions on these supplied offers. Some first failures changed. Five of the 17 trajectories did worse or tied. This is an exploratory comparison using two earlier panels. It motivated [a separate transfer test](ORDERING.md) with fixed order choices.

## Charge one restriction at a time

Each column counts distinct answers, including initialization. The first four columns are exact **offline** minima. They can use every answer to choose a proof, but the revealed subset must imply the required result for every completion of its missing bits. Lazy is what an actual, future-blind rule spent in the replay.

* **Verdicts** proves the whole approval path with arbitrary answers.
* **First** must also name the first failing task at each rejection. A different task order can change this contract.
* **Prefix** reads each model and task in its original item order.
* **Batch** must also stop at batch boundaries of 64 or at a final partial batch. It reoptimizes. Rounding an existing proof can overpay.
* **Lazy** buys batches while the sequence unfolds and may return to an earlier approved model.

| Data | First task by size | Verdicts | First | Prefix | Batch | Lazy |
|---|---|---:|---:|---:|---:|---:|
| Additional | Small | 4,298,786 | 4,979,339 | 6,041,099 | 6,111,978 | 6,152,777 |
| Additional | Large | 4,298,786 | 4,613,620 | 5,245,702 | 5,300,128 | 5,353,708 |
| Development | Small | 4,064,151 | 5,001,366 | 6,340,717 | 6,419,424 | 6,456,743 |
| Development | Large | 4,064,151 | 4,233,142 | 4,861,956 | 4,914,702 | 4,962,481 |

| Data | First task by size | Name a failure | Respect prefixes | Buy batches | Lazy above minimum | Last gap / Lazy | Last gap across runs |
|---|---|---:|---:|---:|---:|---:|---:|
| Additional | Small | 680,553 | 1,061,760 | 70,879 | 40,799 | 0.663% | 193–4,216 |
| Additional | Large | 314,834 | 632,082 | 54,426 | 53,580 | 1.001% | 1,943–4,399 |
| Development | Small | 937,215 | 1,339,351 | 78,707 | 37,319 | 0.578% | 689–3,717 |
| Development | Large | 168,991 | 628,814 | 52,746 | 47,779 | 0.963% | 861–3,876 |

Reading each task in its recorded item order adds the most in all four rows. Calling the entire 1,853,991-answer gap on the additional small-first panel an online penalty would attribute the costs of disclosure, ordering and batching to the controller. These increments depend on the order of the restrictions. For a passing trajectory some undisclosed answers may be needed if offers continue past its end.

## Two ways to change ordering

Lazy ×1 may stop after an individual item. Compare this bill to the unbatched Prefix minimum for the same task priority. The last three columns return to batches of 64 and reverse the task order, holding within-task order fixed.

| Data | Lazy ×1 small first | Above Prefix | Paid answers saved by reversal | Pooled share | Runs with strict savings |
|---|---:|---:|---:|---:|---:|
| Additional | 6,108,617 | 67,518 | 799,069 | 12.987% | 12/17 |
| Development | 6,405,719 | 65,002 | 1,494,262 | 23.143% | 14/18 |

The 18 development runs have 500 offers. The 17 additional runs have 498. The [excluded singleton](../results/peak_inputs/ineligible.csv) has only step 57,500. Every eligible short trajectory remains. Items are the same eight aligned tasks. Switching costs and time are outside this count. See the [one-visit rule](RECORD-RESULTS.md) for the cost trade-off.

## Audit

~~~sh
python -B -S verify_order.py --exact
python -B -S verify_order.py --json
bash order.sh
~~~

The [forward procedure](../scripts/order_study.py) stores each proof in the [additional](../results/order/additional.json.gz) and [development](../results/order/development.json.gz) archives. Separate [bit](../scripts/bit_check.py) and [backward prefix](../scripts/backward_prefix.py) computations verify optimality, and [small exhaustive tests](../tests/test_order.py) check the universal completion requirement. The shell script regenerates the witnesses and compares their uncompressed bytes.

## Every trajectory

Columns without the Reversed label use ascending task size. Reversal leaves the verdict minimum unchanged. Ordered is shortened to Prefix. Lazy uses 64 unless marked ×1.

### Additional panel

| Run | Offers | Verdicts | First | Prefix | Batch | Lazy | Lazy ×1 | Reversed first | Reversed prefix | Reversed batch | Reversed Lazy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dclm-baseline-25p-dolma1.7-75p-1B-2 | 27 | 162,516 | 216,825 | 289,512 | 293,206 | 294,214 | 291,801 | 186,296 | 227,566 | 229,773 | 232,278 |
| dclm-baseline-25p-dolma1.7-75p-1B-4 | 27 | 306,932 | 313,376 | 337,320 | 341,030 | 344,275 | 343,464 | 326,047 | 354,144 | 358,002 | 361,317 |
| dclm-baseline-25p-dolma1.7-75p-1B-5 | 27 | 231,566 | 245,588 | 284,179 | 287,553 | 290,500 | 288,682 | 271,223 | 317,662 | 320,881 | 323,645 |
| dclm-baseline-25p-dolma1.7-75p-750M-14 | 22 | 126,244 | 193,524 | 289,182 | 293,263 | 294,037 | 290,176 | 126,244 | 155,154 | 156,808 | 159,202 |
| dclm-baseline-25p-dolma1.7-75p-750M-15 | 22 | 55,538 | 149,329 | 266,397 | 271,404 | 271,597 | 266,738 | 55,538 | 88,914 | 89,797 | 91,746 |
| dclm-baseline-25p-dolma1.7-75p-750M-2 | 50 | 515,866 | 561,146 | 635,912 | 642,788 | 646,395 | 642,241 | 535,176 | 577,998 | 584,004 | 588,403 |
| dolma1.7-no-math-no-code-1B-2 | 27 | 207,171 | 226,072 | 272,526 | 275,508 | 277,484 | 275,726 | 263,897 | 326,279 | 329,650 | 331,593 |
| dolma1.7-no-math-no-code-1B-5 | 27 | 271,588 | 285,177 | 319,201 | 322,518 | 324,594 | 323,239 | 296,037 | 332,640 | 335,981 | 338,553 |
| dolma1.7-no-math-no-code-750M-14 | 22 | 182,551 | 226,203 | 283,754 | 286,974 | 290,649 | 288,373 | 183,514 | 207,567 | 209,659 | 213,531 |
| dolma1.7-no-math-no-code-750M-15 | 22 | 181,646 | 211,574 | 269,128 | 272,176 | 273,829 | 271,402 | 196,096 | 230,332 | 232,580 | 234,823 |
| dolma1.7-no-math-no-code-750M-2 | 50 | 447,417 | 464,272 | 512,766 | 518,356 | 522,572 | 518,958 | 542,266 | 629,865 | 636,431 | 640,427 |
| falcon-with-cc-top-20p-1B-2 | 27 | 247,376 | 286,884 | 339,503 | 342,820 | 346,690 | 345,193 | 256,104 | 285,099 | 287,839 | 292,172 |
| falcon-with-cc-top-20p-1B-4 | 27 | 332,749 | 343,005 | 368,294 | 372,217 | 375,991 | 375,680 | 332,749 | 348,535 | 352,339 | 356,483 |
| falcon-with-cc-top-20p-1B-5 | 27 | 261,517 | 305,402 | 365,185 | 369,549 | 372,894 | 370,382 | 261,517 | 286,453 | 289,790 | 293,880 |
| falcon-with-cc-top-20p-750M-14 | 22 | 149,391 | 210,337 | 287,353 | 290,609 | 291,462 | 288,410 | 150,150 | 178,547 | 180,286 | 182,664 |
| falcon-with-cc-top-20p-750M-15 | 22 | 138,253 | 192,991 | 274,662 | 278,273 | 279,094 | 275,873 | 148,640 | 177,614 | 179,298 | 182,057 |
| falcon-with-cc-top-20p-750M-2 | 50 | 480,465 | 547,634 | 646,225 | 653,734 | 656,500 | 652,279 | 482,126 | 521,333 | 527,010 | 530,934 |

### Development panel

| Run | Offers | Verdicts | First | Prefix | Batch | Lazy | Lazy ×1 | Reversed first | Reversed prefix | Reversed batch | Reversed Lazy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dclm-baseline-top-10p-1B-2 | 27 | 296,445 | 325,230 | 367,793 | 372,122 | 374,978 | 373,603 | 296,445 | 318,496 | 322,079 | 325,272 |
| dclm-baseline-top-10p-1B-4 | 27 | 308,090 | 325,733 | 359,139 | 363,155 | 366,162 | 365,012 | 313,865 | 335,942 | 339,697 | 343,025 |
| dclm-baseline-top-10p-1B-5 | 28 | 224,956 | 293,960 | 368,629 | 372,855 | 376,082 | 373,170 | 232,558 | 272,395 | 275,220 | 278,454 |
| dclm-baseline-top-10p-750M-14 | 9 | 106,145 | 107,316 | 123,339 | 124,631 | 125,569 | 125,017 | 106,908 | 122,666 | 123,888 | 124,757 |
| dclm-baseline-top-10p-750M-15 | 9 | 83,096 | 99,303 | 131,668 | 133,053 | 133,818 | 132,907 | 83,096 | 101,789 | 102,903 | 103,764 |
| dclm-baseline-top-10p-750M-2 | 51 | 473,097 | 560,191 | 677,751 | 686,270 | 688,016 | 682,841 | 473,097 | 513,432 | 519,154 | 522,950 |
| dolma1.7-no-reddit-1B-2 | 27 | 294,457 | 305,369 | 336,028 | 339,780 | 341,984 | 340,981 | 310,543 | 339,957 | 343,753 | 346,138 |
| dolma1.7-no-reddit-1B-4 | 26 | 281,184 | 291,521 | 319,035 | 322,441 | 326,158 | 325,145 | 301,214 | 333,226 | 336,683 | 340,217 |
| dolma1.7-no-reddit-1B-5 | 27 | 156,078 | 171,486 | 215,161 | 218,155 | 220,453 | 218,531 | 227,758 | 293,510 | 296,614 | 298,623 |
| dolma1.7-no-reddit-750M-14 | 22 | 149,218 | 199,191 | 283,064 | 286,892 | 287,581 | 284,266 | 155,940 | 189,701 | 191,816 | 193,678 |
| dolma1.7-no-reddit-750M-15 | 22 | 155,271 | 181,652 | 226,448 | 228,936 | 231,329 | 229,535 | 182,096 | 223,438 | 225,732 | 228,400 |
| dolma1.7-no-reddit-750M-2 | 50 | 329,596 | 463,592 | 648,686 | 656,896 | 657,613 | 650,320 | 329,596 | 380,235 | 384,348 | 387,370 |
| falcon-with-cc-1B-2 | 27 | 319,654 | 325,544 | 347,575 | 351,415 | 355,105 | 354,375 | 332,156 | 355,425 | 359,341 | 363,217 |
| falcon-with-cc-1B-4 | 27 | 226,923 | 278,864 | 351,782 | 355,488 | 357,061 | 354,993 | 227,929 | 255,834 | 258,528 | 261,966 |
| falcon-with-cc-1B-5 | 27 | 213,470 | 283,317 | 364,947 | 368,899 | 371,960 | 369,214 | 213,470 | 246,487 | 249,077 | 252,671 |
| falcon-with-cc-750M-14 | 22 | 65,223 | 158,952 | 278,548 | 283,669 | 284,534 | 279,567 | 65,223 | 100,288 | 101,315 | 102,321 |
| falcon-with-cc-750M-15 | 22 | 183,841 | 232,974 | 300,062 | 303,418 | 305,705 | 303,328 | 183,841 | 212,190 | 214,279 | 216,931 |
| falcon-with-cc-750M-2 | 50 | 197,407 | 397,171 | 641,062 | 651,349 | 652,635 | 642,914 | 197,407 | 266,945 | 270,275 | 272,727 |
