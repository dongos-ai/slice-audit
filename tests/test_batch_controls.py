"""Separate the effects of row priority and when the leader is reconsidered."""

from itertools import product
import unittest

import numpy as np

from src.batch_order import BatchResult, learn_batches
from src.record_session import RecordOffer


def two_rejections():
    # B is logged first. Both challengers miss all four B answers, so the
    # two initial bills are 10 + 4 each. No A answers have been bought.
    row = RecordOffer("trial", "block", "start", 1, 14, (0, 4))
    return [[(row, (2, 1))], [(row, (4, 1))]]


class BatchControls(unittest.TestCase):
    def test_four_distinct_acquisition_bills_for_one_optimum(self):
        # A first can cost 5 + 3 on the rejections, tying B's 4 + 4.
        # A wins the optimistic tie. Its range widths are 5 and 7, both
        # over six unread answers. Width therefore prefers the second run.
        # One observed hit anywhere breaks the tie in B's favor. Finishing
        # the selected A vote instead requires two or four observed hits.
        logs = two_rejections()
        truth = np.array([[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=bool)
        expected = {
            ("width", "batch"): (1, 1),
            ("chronological", "batch"): (0, 2),
            ("chronological", "vote"): (0, 3),
            ("width", "vote"): (1, 4),
        }

        def check(run, count, **options):
            calls = []

            def score(index, model, ids):
                calls.append((index, model, ids.item()))
                return truth[index, ids]

            result = learn_batches((6, 4), (1, 0), logs, score, batch=1, **options)
            self.assertEqual(calls, [(run, "trial", i) for i in range(count)])
            self.assertEqual(result, BatchResult((1, 0), 28, count, count))

        for (priority, interval), (run, count) in expected.items():
            with self.subTest(priority=priority, reconsider=interval):
                check(run, count, priority=priority, reconsider=interval)
        check(1, 1)  # The default is width per unread answer and one batch.

    def test_smaller_absolute_width_can_win_and_zero_hurdles_are_free(self):
        # The first run has only A in doubt, the second only B. The known
        # C failure costs three. Choosing A, B, C gives price ranges [3,9]
        # and [1,6]. The second row wins on ratio 5/3 despite width 5 < 6.
        row = RecordOffer("trial", "block", "start", 2, 15, (0, 0, 3))
        logs = [[(row, (4, 0, 1))], [(row, (0, 3, 1))]]
        for priority, interval in product(("width", "chronological"), ("batch", "vote")):
            calls = []

            def score(run, model, ids):
                calls.append((run, ids.item()))
                return np.ones(1, dtype=bool)

            with self.subTest(priority=priority, reconsider=interval):
                result = learn_batches(
                    (6, 3, 3),
                    (2, 1, 0),
                    logs,
                    score,
                    batch=1,
                    priority=priority,
                    reconsider=interval,
                )
                a = [(0, i) for i in range(1 if interval == "batch" else 4)]
                b = [(1, i) for i in (6, 7, 8)]
                self.assertEqual(calls, b + a if priority == "width" else a + b)
                self.assertEqual(result, BatchResult((2, 0, 1), 30, len(calls), len(calls)))

    def test_invalid_controls_stop_before_any_scorer_call(self):
        def forbidden(*args):
            self.fail("invalid configuration bought answers")

        for key, values in (
            ("priority", ("batch", "Width", "", True, None, ["width"], np.str_("width"))),
            ("reconsider", ("width", "vote ", "", 1, None, ["vote"], np.str_("batch"))),
        ):
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    learn_batches(
                        (6, 4), (1, 0), two_rejections(), forbidden, batch=1, **{key: value}
                    )
