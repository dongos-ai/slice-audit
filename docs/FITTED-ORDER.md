# Order fixed before loading the transfer archives

[Comparison design](ORDERING.md) · [Input rows and fit](fitted-order.json) · [Subset algorithm](../src/task_order.py) · [Independent exhaustive pricing](../scripts/order_prices.py)

The training data are the 35 already observed peak trajectories with 998 offers. Only upstream file metadata for the three transfer mixtures has been reviewed. The following orders and pooled costs are fixed for the test. Each tuple gives task indices starting at zero in the published suite.

| Rule | Indices in evaluation order | Training answers |
|---|---|---:|
| Small first | 4, 0, 3, 7, 5, 6, 1, 2 | 12,647,433 |
| Large first | 2, 1, 6, 5, 7, 3, 0, 4 | 10,360,080 |
| Failure rate per answer | 2, 3, 4, 1, 7, 6, 0, 5 | 9,888,562 |
| Subset optimum | 2, 3, 4, 7, 1, 0, 5, 6 | 9,882,405 |

Of 40,320 permutations, two share the optimal training bill. The declared tie break selects **BoolQ, CSQA, OpenBookQA, WinoGrande, ARC Easy, ARC Challenge, PIQA, SocialIQA**. The exact optimum and the rate rule share their first three tasks. The training gap of only 6,157 answers leaves open whether the additional complexity pays off. The test uses this one order even if it loses.

The transfer question compares learned ordering with large first. It is also important to see whether a cheap rate calculation performs as well as subset optimization. All four methods determine a first failed task in the chosen order. A change in that diagnostic is expected when tasks move.
