# How many scores justify reopening a model?

[Change the switch price](../peaks.html#visits) · [Follow-up design](RECORD.md) · [Proof](RECORD-PROOF.md) · [Benchmark](PEAK-RESULTS.md) · [Independent checker](../verify_record.py)

**On the additional panel, returning to old models saves work only when a switch costs less than 1.9554 answers on average in the pooled accounting model.** This compares Lazy with Record. A switch worth two answers already makes Lazy more expensive by **437** answer-equivalents over 498 offers. The study does not measure the switch cost. It shows the price at which a choice changes.

## Save work without a second visit

Commit scores every promoted model to completion. Only the future hurdle matters. Suppose a task contains 100 questions, permits a drop of three and has a previous high of 80. After observing 77 hits and 20 misses, even all three remaining hits could at best tie the high. The release passed and the hurdle stays at 77. It is safe to discard the model before scoring the last three if the batch boundary permits.

**Record** stops once the hurdle is known. On an approved offer it may need extra purchases after the verdict. **Terminal** receives advance notice that the last offer ends the sequence. Only on that offer can it omit this final work. The [proof](RECORD-PROOF.md) gives a matching per-task lower bound under fixed within-task prefix order, whole batches, one visit per model in order of introduction and disclosure of the first failed task. The result covers every completion of unseen answers. It does not apply when a checker can choose individual examples, discard the first-failure requirement or come back after seeing future responses.

The following totals separate the benefit of avoiding cleanup from the benefit of returning to old weights. Each unit is a model and question pair. Commit, Record and Terminal used the same number of switches on these traces. The known-end saving is Record minus Terminal.

| Panel | First task · batch | Commit | Record | Terminal | Lazy | Switches, Record | Switches, Lazy | Known end saves |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Additional | Small · 64 | 6,186,443 | 6,171,930 | 6,169,244 | 6,152,777 | 498 | 10,293 | 2,686 |
| Additional | Large · 64 | 5,388,993 | 5,374,480 | 5,371,794 | 5,353,708 | 498 | 9,983 | 2,686 |
| Additional | Small · 1 | 6,150,920 | 6,113,135 | 6,109,041 | 6,108,617 | 498 | 264,339 | 4,094 |
| Development | Small · 64 | 6,486,577 | 6,475,503 | 6,471,685 | 6,456,743 | 500 | 10,568 | 3,818 |
| Development | Large · 64 | 4,996,674 | 4,985,600 | 4,981,782 | 4,962,481 | 500 | 10,288 | 3,818 |
| Development | Small · 1 | 6,441,847 | 6,411,419 | 6,406,073 | 6,405,719 | 500 | 277,928 | 5,346 |

Record preserved the ability to continue, saving 14,513 answers over Commit in the main additional panel. Terminal saved another 2,686. Lazy made 10,293 switches and read 19,153 fewer answers than Record. At every completed prefix, for each model and task, the actual purchases satisfied **Lazy ⊆ Terminal ⊆ Record ⊆ Commit**. The verifier reconstructs the shortest necessary prefixes from positions of hits and misses. It also checks the recorded switches, tasks and verdicts. The [six-policy example](../examples/peaks.py) uses the public scorer interface.

## Pricing switches

Pay one per score and λ per switch. For the main additional comparison, Record costs **6,171,930 + 498λ** while Lazy costs **6,152,777 + 10,293λ**. Lazy saves **19,153 − 9,795λ**. The pooled tie is 19,153/9,795. Including the same initial load for both would cancel. A different loading price per model, cached weights, multi-device placement or nonuniform question lengths could change these conclusions.

Each row compares Lazy with the named policy. The last four columns count runs on which Lazy was cheaper / tied / dearer at the indicated λ. A pooled tie uses summed bills. Last run tie is the largest isolated nonnegative price at which any one run ties. A single common cost above this price suffices to remove every strict Lazy advantage in the measured cases. Small and large denote which tasks are visited first. The 1-item batch is a sensitivity.

| Panel | First task · batch | vs | Pooled tie | Last run tie | 0 | 1 | 10 | 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Additional | Small · 64 | record | 19153/9795 | 2123/606 | 17 / 0 / 0 | 15 / 0 / 2 | 0 / 0 / 17 | 0 / 0 / 17 |
| Additional | Small · 64 | terminal | 5489/3265 | 653/202 | 17 / 0 / 0 | 13 / 0 / 4 | 0 / 0 / 17 | 0 / 0 / 17 |
| Additional | Small · 64 | commit | 11222/3265 | 4169/717 | 17 / 0 / 0 | 16 / 0 / 1 | 0 / 0 / 17 | 0 / 0 / 17 |
| Additional | Large · 64 | record | 20772/9485 | 2123/600 | 17 / 0 / 0 | 17 / 0 / 0 | 0 / 0 / 17 | 0 / 0 / 17 |
| Additional | Large · 64 | terminal | 18086/9485 | 653/200 | 17 / 0 / 0 | 14 / 0 / 3 | 0 / 0 / 17 | 0 / 0 / 17 |
| Additional | Large · 64 | commit | 7057/1897 | 4290/701 | 17 / 0 / 0 | 17 / 0 / 0 | 0 / 0 / 17 | 0 / 0 / 17 |
| Additional | Small · 1 | record | 1506/87947 | 491/14354 | 13 / 4 / 0 | 0 / 0 / 17 | 0 / 0 / 17 | 0 / 0 / 17 |
| Additional | Small · 1 | terminal | 424/263841 | 58/2881 | 2 / 15 / 0 | 0 / 0 / 17 | 0 / 0 / 17 | 0 / 0 / 17 |
| Additional | Small · 1 | commit | 14101/87947 | 2834/8353 | 17 / 0 / 0 | 0 / 0 / 17 | 0 / 0 / 17 | 0 / 0 / 17 |
| Development | Small · 64 | record | 4690/2517 | 2423/699 | 18 / 0 / 0 | 14 / 0 / 4 | 0 / 0 / 18 | 0 / 0 / 18 |
| Development | Small · 64 | terminal | 7471/5034 | 665/233 | 18 / 0 / 0 | 12 / 0 / 6 | 0 / 0 / 18 | 0 / 0 / 18 |
| Development | Small · 64 | commit | 14917/5034 | 1523/233 | 18 / 0 / 0 | 17 / 0 / 1 | 0 / 0 / 18 | 0 / 0 / 18 |
| Development | Large · 64 | record | 23119/9788 | 1305/332 | 18 / 0 / 0 | 18 / 0 / 0 | 0 / 0 / 18 | 0 / 0 / 18 |
| Development | Large · 64 | terminal | 19301/9788 | 1575/412 | 18 / 0 / 0 | 17 / 0 / 1 | 0 / 0 / 18 | 0 / 0 / 18 |
| Development | Large · 64 | commit | 34193/9788 | 1189/166 | 18 / 0 / 0 | 18 / 0 / 0 | 0 / 0 / 18 | 0 / 0 / 18 |
| Development | Small · 1 | record | 475/23119 | 535/13557 | 12 / 6 / 0 | 0 / 0 / 18 | 0 / 0 / 18 | 0 / 0 / 18 |
| Development | Small · 1 | terminal | 59/46238 | 177/7715 | 1 / 17 / 0 | 0 / 0 / 18 | 0 / 0 / 18 | 0 / 0 / 18 |
| Development | Small · 1 | commit | 9032/69357 | 5609/16051 | 18 / 0 / 0 | 0 / 0 / 18 | 0 / 0 / 18 | 0 / 0 / 18 |

The largest run threshold for Record on the additional panel is 2,123/606 ≈ 3.5033 answers per switch, on Falcon with CC top 20%, 1B seed 4. This is distinct from the pooled threshold. A single saved question need not offset a model switch, especially when the scoring batch shrinks.

## All main trajectories

Extra switches are Lazy minus Record. Each last column gives the switch price in answer units at which that run ties. A price below the threshold favors Lazy. The records are reused from the [peak comparison](PEAK-RESULTS.md). This exploratory calculation was designed after seeing the development switch counts.

### Additional

| Model run | Commit | Record | Terminal | Lazy | Extra switches | Record tie |
|---|---:|---:|---:|---:|---:|---:|
| dclm-baseline-25p-dolma1.7-75p-1B-2 | 295,379 | 295,048 | 295,048 | 294,214 | 524 | 417/262 |
| dclm-baseline-25p-dolma1.7-75p-1B-4 | 347,529 | 346,081 | 345,920 | 344,275 | 608 | 903/304 |
| dclm-baseline-25p-dolma1.7-75p-1B-5 | 292,424 | 291,942 | 291,611 | 290,500 | 547 | 1442/547 |
| dclm-baseline-25p-dolma1.7-75p-750M-14 | 295,028 | 294,590 | 294,228 | 294,037 | 500 | 553/500 |
| dclm-baseline-25p-dolma1.7-75p-750M-15 | 271,616 | 271,616 | 271,616 | 271,597 | 441 | 19/441 |
| dclm-baseline-25p-dolma1.7-75p-750M-2 | 650,202 | 648,836 | 648,568 | 646,395 | 750 | 2441/750 |
| dolma1.7-no-math-no-code-1B-2 | 279,086 | 278,348 | 278,115 | 277,484 | 531 | 96/59 |
| dolma1.7-no-math-no-code-1B-5 | 327,353 | 326,011 | 325,793 | 324,594 | 576 | 1417/576 |
| dolma1.7-no-math-no-code-750M-14 | 291,528 | 291,198 | 291,198 | 290,649 | 538 | 549/538 |
| dolma1.7-no-math-no-code-750M-15 | 275,045 | 274,558 | 274,217 | 273,829 | 530 | 729/530 |
| dolma1.7-no-math-no-code-750M-2 | 525,583 | 523,728 | 523,728 | 522,572 | 719 | 1156/719 |
| falcon-with-cc-top-20p-1B-2 | 348,593 | 348,096 | 347,808 | 346,690 | 596 | 703/298 |
| falcon-with-cc-top-20p-1B-4 | 379,456 | 378,114 | 377,950 | 375,991 | 606 | 2123/606 |
| falcon-with-cc-top-20p-1B-5 | 374,668 | 373,783 | 373,632 | 372,894 | 585 | 889/585 |
| falcon-with-cc-top-20p-750M-14 | 292,261 | 291,792 | 291,792 | 291,462 | 515 | 66/103 |
| falcon-with-cc-top-20p-750M-15 | 280,023 | 279,661 | 279,661 | 279,094 | 512 | 567/512 |
| falcon-with-cc-top-20p-750M-2 | 660,669 | 658,528 | 658,359 | 656,500 | 717 | 676/239 |

### Development

| Model run | Commit | Record | Terminal | Lazy | Extra switches | Record tie |
|---|---:|---:|---:|---:|---:|---:|
| dclm-baseline-top-10p-1B-2 | 377,690 | 376,909 | 376,587 | 374,978 | 582 | 1931/582 |
| dclm-baseline-top-10p-1B-4 | 369,002 | 368,013 | 367,779 | 366,162 | 592 | 1851/592 |
| dclm-baseline-top-10p-1B-5 | 377,014 | 376,706 | 376,706 | 376,082 | 576 | 13/12 |
| dclm-baseline-top-10p-750M-14 | 126,453 | 126,185 | 126,041 | 125,569 | 448 | 11/8 |
| dclm-baseline-top-10p-750M-15 | 134,725 | 134,490 | 134,227 | 133,818 | 431 | 672/431 |
| dclm-baseline-top-10p-750M-2 | 692,585 | 690,439 | 690,011 | 688,016 | 699 | 2423/699 |
| dolma1.7-no-reddit-1B-2 | 344,729 | 343,801 | 343,458 | 341,984 | 585 | 1817/585 |
| dolma1.7-no-reddit-1B-4 | 328,304 | 327,527 | 327,112 | 326,158 | 600 | 1369/600 |
| dolma1.7-no-reddit-1B-5 | 221,577 | 221,191 | 221,191 | 220,453 | 522 | 41/29 |
| dolma1.7-no-reddit-750M-14 | 288,793 | 288,289 | 287,829 | 287,581 | 501 | 236/167 |
| dolma1.7-no-reddit-750M-15 | 231,893 | 231,563 | 231,563 | 231,329 | 511 | 234/511 |
| dolma1.7-no-reddit-750M-2 | 659,895 | 658,889 | 658,481 | 657,613 | 630 | 638/315 |
| falcon-with-cc-1B-2 | 357,993 | 357,007 | 356,619 | 355,105 | 642 | 317/107 |
| falcon-with-cc-1B-4 | 358,643 | 358,349 | 357,936 | 357,061 | 575 | 56/25 |
| falcon-with-cc-1B-5 | 372,909 | 372,594 | 372,594 | 371,960 | 605 | 634/605 |
| falcon-with-cc-750M-14 | 284,637 | 284,605 | 284,605 | 284,534 | 452 | 71/452 |
| falcon-with-cc-750M-15 | 306,429 | 306,094 | 306,094 | 305,705 | 557 | 389/557 |
| falcon-with-cc-750M-2 | 653,306 | 652,852 | 652,852 | 652,635 | 560 | 31/80 |

## Reproduce

~~~sh
python -S verify_record.py
python -S scripts/record_prices.py --json
~~~

These commands need only Python's standard library. The [replay script](../peaks.sh) rebuilds every policy, the offline minimum witnesses and the interactive report. Use the [published file instructions](VERIFICATION-V2.md#rebuild-the-peak-study) for source verification.
