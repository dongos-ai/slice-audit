"""One visit per model, with and without a known final offer."""

from bisect import bisect_right
from itertools import accumulate, pairwise, product
import unittest

import numpy as np

from src.peak import audit_peaks


def shortest(bits, prior, batch, continue_after):
    """First batch boundary forcing the vote and any required future threshold.

    Every integer from zero to the length of the unread suffix is attainable
    as its hit count. Enumerate those completions independently of the auditor.
    """
    n = len(bits)
    for boundary in range(0, n + batch, batch):
        d = min(boundary, n)
        outcomes = set()
        for additional in range(n - d + 1):
            hits = sum(bits[:d]) + additional
            ship = hits >= prior
            next_minimum = max(prior, hits - 3 * n // 100) if ship and continue_after else prior
            outcomes.add((ship, next_minimum))
        if len(outcomes) == 1:
            return d
    raise AssertionError("complete task must be decisive")


class RecordPolicy(unittest.TestCase):
    def compare(self, rows, sizes, batch=1, order=None):
        offsets = tuple(accumulate(sizes, initial=0))
        tasks = order or tuple(sorted(range(len(sizes)), key=sizes.__getitem__))
        counts = [[sum(row[a:b]) for a, b in pairwise(offsets)] for row in rows]
        accepted = [0]
        truth = []
        for i in range(1, len(rows)):
            failed = next(
                (
                    g for g in tasks
                    if any(100 * (counts[j][g] - counts[i][g]) > 3 * sizes[g] for j in accepted)
                ),
                None,
            )
            if failed is None:
                accepted.append(i)
            truth.append(("ship" if failed is None else "block", failed, str(accepted[-1])))
        answers = np.array(rows, dtype=bool)
        histories, calls = {}, {}
        for policy in ("lazy", "terminal", "record", "commit"):
            cursor = [[0] * len(sizes) for _ in rows]
            log = []

            def choose(incumbent, past):
                self.assertEqual(incumbent, truth[len(log) - 1][2] if log else "0")
                self.assertEqual(past, tuple(row[0] for row in truth[: len(log)]))
                log.append([])
                return str(len(log))

            def score(model, ids):
                j = int(model)
                self.assertFalse(ids.flags.writeable)
                self.assertEqual(ids.dtype, np.int64)
                g = bisect_right(offsets, int(ids[0])) - 1
                start = offsets[g] + cursor[j][g]
                end = min(start + batch, offsets[g + 1])
                self.assertEqual(ids.tolist(), list(range(start, end)))
                cursor[j][g] += len(ids)
                log[-1].append((j, g, len(ids)))
                return answers[j, ids]

            result = audit_peaks(
                sizes, "0", len(rows) - 1, choose, score,
                policy=policy, task_order=order, batch=batch,
            )
            self.assertEqual(
                [(r.decision, r.failed_task, r.next_incumbent) for r in result], truth
            )
            if policy in ("record", "terminal"):
                stream = [j for offer in log for j, _, _ in offer]
                self.assertEqual(stream, sorted(stream))
                for i, requests in enumerate(log, 1):
                    self.assertTrue(all(j == i or (i == 1 and j == 0) for j, _, _ in requests))
            seen = [[0] * len(sizes) for _ in rows]
            for i, (r, requests) in enumerate(zip(result, log, strict=True), 1):
                self.assertEqual(r.paid, sum(n for _, _, n in requests))
                for j, g, n in requests:
                    seen[j][g] += n
                self.assertEqual(r.depths, tuple(map(tuple, seen[: i + 1])))
            histories[policy], calls[policy] = result, log
        # Prefix lengths encode actual sets of purchased model-item pairs.
        for smaller, larger in pairwise(histories.values()):
            for a, b in zip(smaller, larger, strict=True):
                for x, y in zip(a.depths, b.depths, strict=True):
                    self.assertTrue(all(j <= k for j, k in zip(x, y, strict=True)))
        self.assertEqual(histories["terminal"][:-1], histories["record"][:-1])
        return histories, calls

    def check_shortest(self, rows, batch):
        n = len(rows[0])
        paths, _ = self.compare(rows, (n,), batch)
        for policy in ("record", "terminal"):
            prior = 0
            for j, row in enumerate(rows):
                continuing = policy == "record" or j < len(rows) - 1
                required = shortest(row, prior, batch, continuing)
                self.assertEqual(paths[policy][-1].depths[j], (required,))
                if sum(row) >= prior:
                    prior = max(prior, sum(row) - 3 * n // 100)
        return paths

    def test_shortest_prefix_on_every_tiny_trajectory(self):
        for n, models, batch in ((2, 4, 1), (3, 3, 2)):
            for rows in product(tuple(product((0, 1), repeat=n)), repeat=models):
                self.check_shortest(rows, batch)

    def test_clipped_initial_record_and_unread_tied_scores(self):
        # One loss is allowed. At 33 misses both zero and one hit set the
        # same future threshold. A record of two then requires one hit.
        zeros = (0,) * 34
        one = (1,) + (0,) * 33
        two = (1, 1) + (0,) * 32
        rows = [zeros, zeros, two, zeros, one, (1,) * 34]
        result = self.check_shortest(rows, 1)
        record = result["record"]
        self.assertEqual([r.decision for r in record], ["ship", "ship", "block", "ship", "ship"])
        self.assertEqual(record[-1].depths, ((33,), (33,), (34,), (34,), (33,), (34,)))
        self.assertEqual(result["terminal"][-1].paid, 1)
        # Change only unseen final answers. Even the next exact hurdle is unchanged.
        hidden = (0,) * 33 + (1,)
        alternate = self.check_shortest([hidden, hidden, *rows[2:]], 1)
        self.assertEqual(record, alternate["record"])
        for batch in (3, 7, 64):
            self.check_shortest(rows, batch)

    def test_rejection_skips_cleanup_and_promotion_finishes_on_same_model(self):
        rows = [(1, 0, 1, 1, 1), (1, 1, 0, 1, 1), (1, 0, 1, 1, 1)]
        paths, calls = self.compare(rows, (2, 3))
        self.assertEqual(paths["record"][0].depths, ((2, 3), (1, 1)))
        self.assertEqual(paths["record"][0].failed_task, 1)
        self.assertEqual([g for _, g, _ in calls["record"][1]], [0, 1, 1, 1, 0])
        self.assertEqual([g for _, g, _ in calls["terminal"][1]], [0, 1, 1, 1])
        self.assertEqual(paths["record"][-1].depths[1], (1, 1))
        reversed_paths, _ = self.compare(rows, (2, 3), order=(1, 0))
        self.assertEqual(reversed_paths["record"][0].depths[1], (0, 1))

    def test_distinct_task_leaders_with_different_tolerances(self):
        sizes = (35, 2, 67)
        scores = [(35, 1, 58), (34, 2, 63), (33, 2, 67), (35, 2, 61), (35, 1, 60)]
        rows = [
            tuple(int(k < c) for n, c in zip(sizes, counts, strict=True) for k in range(n))
            for counts in scores
        ]
        for batch in (1, 7, 64):
            for order in (None, (2, 0, 1)):
                paths, _ = self.compare(rows, sizes, batch, order)
                record = paths["record"]
                self.assertEqual([r.decision for r in record], ["ship", "block", "ship", "block"])
                self.assertEqual(record[-1].failed_task, 1 if order is None else 2)
                self.assertEqual(record[-1], paths["terminal"][-1])

    def test_known_horizon_can_skip_the_final_model_entirely(self):
        paths = self.check_shortest([(0,), (1,)], 1)
        self.assertEqual(paths["terminal"][0].depths, ((1,), (0,)))
        self.assertEqual(paths["record"][0].depths, ((1,), (1,)))
        extended = self.check_shortest([(0,), (1,), (0,)], 1)
        self.assertEqual(extended["terminal"][0], paths["record"][0])
        self.assertEqual(extended["terminal"][1].decision, "block")

    def test_bad_cleanup_answers_abort_before_next_choice(self):
        for policy in ("terminal", "record"):
            offers = []

            def choose(incumbent, past):
                offers.append((incumbent, past))
                return str(len(offers))

            def score(name, ids):
                with self.assertRaises(ValueError):
                    ids.flags.writeable = True
                return np.zeros(len(ids), dtype=bool if name == "0" else int)

            with self.assertRaisesRegex(ValueError, "Boolean"):
                audit_peaks((1,), "0", 2, choose, score, policy=policy)
            self.assertEqual(offers, [("0", ())])


if __name__ == "__main__":
    unittest.main()
