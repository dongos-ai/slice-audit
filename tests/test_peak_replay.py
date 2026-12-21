"""Compare the accelerated replay with a literal one-batch controller."""

from itertools import product
from random import Random
import unittest

from scripts.peak_replay import replay


POLICIES = ("complete", "eager", "commit", "lazy")


def literal(sizes, hits, policy, order, batch):
    """Recompute every interval directly from the already purchased raw bytes."""
    depth = [[0] * len(sizes) for _ in hits]
    accepted = [0]
    bill = []

    def interval(i, t):
        start = sum(sizes[:t])
        read = depth[i][t]
        lower = sum(hits[i][start : start + read])
        return lower, lower + sizes[t] - read

    def buy(i, t):
        step = min(batch, sizes[t] - depth[i][t])
        if step <= 0:
            raise AssertionError("attempted to buy a completed cell")
        depth[i][t] += step
        bill.append((i, step))

    def finish(i, t):
        while depth[i][t] < sizes[t]:
            buy(i, t)

    if policy != "lazy":
        for t in order:
            finish(0, t)
    receipts = []
    cursor = 0
    for i in range(1, len(hits)):
        failed = None
        for t in order:
            drop = 3 * sizes[t] // 100
            if policy == "complete":
                finish(i, t)
            while True:
                lo = max(interval(j, t)[0] for j in accepted)
                hi = max(interval(j, t)[1] for j in accepted)
                x, y = interval(i, t)
                if x >= hi - drop:
                    if policy == "eager":
                        finish(i, t)
                    break
                if y < lo - drop:
                    if failed is None:
                        failed = t
                    break
                if x < lo - drop and y >= hi - drop:
                    buy(i, t)
                else:
                    unfinished = (j for j in accepted if depth[j][t] < sizes[t])
                    buy(max(unfinished, key=lambda j: interval(j, t)[1]), t)
            if failed is not None and policy != "complete":
                break
        if failed is None:
            accepted.append(i)
            if policy == "commit":
                for t in order:
                    finish(i, t)
        receipts.append(
            dict(
                decision="ship" if failed is None else "block",
                failed_task=failed,
                depths=[row.copy() for row in depth[: i + 1]],
                paid=sum(step for _, step in bill[cursor:]),
                switches=sum(
                    bill[k - 1][0] != bill[k][0] for k in range(max(1, cursor), len(bill))
                ),
            )
        )
        cursor = len(bill)
    return receipts


class PeakReplay(unittest.TestCase):
    def compare(self, sizes, hits, order, batch):
        rows = {}
        for policy in POLICIES:
            got = replay(sizes, hits, policy, order, batch)
            self.assertEqual(got, literal(sizes, hits, policy, order, batch), policy)
            rows[policy] = got
        for i, row in enumerate(rows["complete"]):
            for policy in POLICIES[1:]:
                actual = rows[policy][i]
                self.assertEqual(actual["decision"], row["decision"])
                self.assertEqual(actual["failed_task"], row["failed_task"])

    def test_all_two_offer_three_bit_sequences(self):
        models = [bytes(x) for x in product((0, 1), repeat=3)]
        for sequence in product(models, repeat=3):
            self.compare((1, 2), list(sequence), (1, 0), 1)

    def test_nonzero_drops_irregular_batches_and_reversed_order(self):
        rng = Random(409)
        sizes = (34, 7, 67)
        for _ in range(4):
            hits = [bytes(rng.randrange(2) for _ in range(sum(sizes))) for _ in range(6)]
            for batch in (1, 3, 64, 100):
                for order in ((1, 0, 2), (2, 0, 1)):
                    self.compare(sizes, hits, order, batch)

    def test_complete_charges_all_and_names_first_failed_task(self):
        hits = [bytes([1] * 5), bytes(5), bytes([1] * 5)]
        for order in ((0, 1), (1, 0)):
            first, second = replay((3, 2), hits, "complete", order)
            self.assertEqual(first["failed_task"], order[0])
            self.assertEqual(first["depths"], [[3, 2], [3, 2]])
            self.assertEqual([first["paid"], second["paid"]], [10, 5])
            self.assertEqual([first["switches"], second["switches"]], [1, 1])
            self.assertIsNone(second["failed_task"])

    def test_commit_finishes_only_promoted_challengers_and_keeps_rejects(self):
        hits = [
            bytes([1, 0, 0, 1, 1]),
            bytes([1, 0, 1, 0, 0]),
            bytes([1, 1, 1, 1, 1]),
            bytes([1, 0, 0, 1, 1]),
        ]
        rows = replay((3, 2), hits, "commit", (0, 1), 1)
        self.assertEqual([r["failed_task"] for r in rows], [1, None, 0])
        self.assertEqual([r["paid"] for r in rows], [7, 5, 2])
        self.assertEqual([r["switches"] for r in rows], [1, 1, 1])
        self.assertEqual(rows[-1]["depths"], [[3, 2], [1, 1], [3, 2], [2, 0]])
        eager = replay((3, 2), hits, "eager", (0, 1), 1)
        self.assertEqual(eager[0]["depths"], [[3, 2], [3, 1]])

    def test_lazy_earliest_unfinished_tie_and_cross_offer_switch(self):
        # Both accepted references reach 32 observed errors with one item
        # left. Only the earlier reference's next bit forces the block.
        hits = [bytes([1, 1] + [0] * 32 + [1]), bytes([1, 1] + [0] * 33), bytes(35)]
        rows = replay((35,), hits, "lazy", (0,), 2)
        self.assertEqual(rows, literal((35,), hits, "lazy", (0,), 2))
        self.assertEqual(rows[0]["depths"], [[34], [2]])
        self.assertEqual(rows[1]["depths"], [[35], [34], [34]])
        self.assertEqual([r["paid"] for r in rows], [36, 67])
        self.assertEqual([r["switches"] for r in rows], [2, 34])
        self.assertEqual([r["decision"] for r in rows], ["ship", "block"])

    def test_lazy_charges_only_models_actually_scored(self):
        rows = replay((2,), [bytes(2)] * 3, "lazy", (0,))
        self.assertEqual(rows[0]["depths"], [[2], [0]])
        self.assertEqual(rows[1]["depths"], [[2], [2], [0]])
        self.assertEqual([r["switches"] for r in rows], [0, 1])
        self.assertEqual([r["paid"] for r in rows], [2, 2])

    def test_input_shape_and_binary_values(self):
        valid = dict(sizes=(1, 1), hits=[bytes(2)] * 2, policy="lazy", task_order=(0, 1))
        for change in (
            dict(batch=0),
            dict(batch=True),
            dict(sizes=(2, 0)),
            dict(policy="other"),
            dict(task_order=(1, 1)),
            dict(task_order=(True, 0)),
            dict(hits=[]),
            dict(hits=[bytes(2), bytes(1)]),
            dict(hits=[bytes(2), bytes([0, 2])]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay(**{**valid, **change})


if __name__ == "__main__":
    unittest.main()
