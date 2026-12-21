"""The retrospective scorer must charge exactly the evidence it exposes."""

from unittest import TestCase

import numpy as np

from scripts.learn_study import Meter, restore


class QueryAccounting(TestCase):
    def setUp(self):
        # A fails immediately. B requires two out of five. C passes for free.
        self.sources = [("row", (1, 2), (bytes([1] * 7), bytes([0, 1, 0, 1, 0, 1, 0])))]
        self.raw = [dict(name="row", models=["1", "2"], offers=[[8, [1, 2, 0], [1, 0, 0], 0]])]
        self.paths = restore(self.raw, self.sources)
        self.meter = Meter((1, 5, 1), (0, 1, 2), self.paths, self.sources, batch=2)

    def test_receipt_and_disjoint_prefixes(self):
        first = self.meter(0, "2", np.array([1, 2]))
        self.assertEqual(first.tolist(), [True, False])
        with self.assertRaisesRegex(ValueError, "unfinished"):
            self.meter.verify(2)
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.meter(0, "2", np.array([1, 2]))
        self.meter(0, "2", np.array([3, 4]))
        self.meter.verify(4)
        self.assertEqual(self.meter.calls, 2)
        with self.assertRaisesRegex(ValueError, "decisive"):
            self.meter(0, "2", np.array([5]))
        with self.assertRaisesRegex(ValueError, "unbilled"):
            self.meter.verify(5)

    def test_no_unrequested_metadata_or_hidden_crossovers(self):
        for run, name, ids in (
            (1, "2", [1, 2]),
            (0, "1", [1, 2]),
            (0, "2", [0]),
            (0, "2", [6]),
            (0, "2", [1, 3]),
            (0, "2", [1]),
            (0, "2", [3, 4]),
        ):
            with self.assertRaises(ValueError):
                self.meter(run, name, np.array(ids))
        self.assertEqual(self.meter.paid, 0)
        self.assertEqual(self.meter.calls, 0)

    def test_identity_change_rejected(self):
        self.raw[0]["models"][1] = "3"
        with self.assertRaisesRegex(ValueError, "trajectory"):
            restore(self.raw, self.sources)
