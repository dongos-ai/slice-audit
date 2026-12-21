"""Input contracts for source records and public net-accuracy decisions."""

import unittest

import numpy as np

from scripts.datadecide import scored_row
from src.releases import target_sets


class PublishedRows(unittest.TestCase):
    def setUp(self):
        self.metrics = dict(correct_choice=0, predicted_index_per_char=1, acc_per_char=0)
        self.row = dict(
            doc_id=0, native_id=None, label=0, model_output=[{}, {}], metrics=self.metrics
        )

    def test_valid_miss_and_variable_choice_count(self):
        self.assertEqual(scored_row(self.row), ((0, None, 0), False))
        five = self.row | dict(
            model_output=[{}] * 5,
            label=4,
            metrics=dict(correct_choice=4, predicted_index_per_char=4, acc_per_char=1.0),
        )
        self.assertEqual(scored_row(five), ((0, None, 4), True))

    def test_bad_index_must_not_turn_into_a_miss(self):
        for invalid in (-1, None, 2, 1.0, True):
            with self.subTest(index=invalid), self.assertRaises(ValueError):
                scored_row(
                    self.row | dict(metrics=self.metrics | dict(predicted_index_per_char=invalid))
                )

    def test_invalid_record_or_score(self):
        for change in (
            dict(doc_id=-1),
            dict(doc_id=False),
            dict(label=False),
            dict(label=1),
            dict(model_output=[]),
            dict(model_output="ab"),
            dict(label=2, metrics=self.metrics | dict(correct_choice=2)),
            dict(metrics=self.metrics | dict(acc_per_char=1)),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                scored_row(self.row | change)


class FixedRule(unittest.TestCase):
    def test_immutable_snapshot_keeps_threshold_and_strata_aligned(self):
        original = np.ones(100, dtype=bool)
        rule = target_sets([100], original)
        original[:] = False
        self.assertTrue(rule.reference.all())
        with self.assertRaises(ValueError):
            rule.reference.flags.writeable = True
        self.assertEqual(rule.vote([True] * 3 + [False] * 97), "ship")
        self.assertEqual(rule.vote(np.arange(100) < 4), "block")

    def test_reject_nonboolean_missing_and_wrong_shape_even_when_vacuous(self):
        incomplete = np.ma.array([True, False], mask=[False, True])
        for bits in ([1, 0], [True], [True, False, False], [[True, False]], False, incomplete):
            with self.subTest(bits=bits), self.assertRaises(ValueError):
                target_sets([2], [False, False]).vote(bits)
            with self.subTest(reference=bits), self.assertRaises(ValueError):
                target_sets([2], bits)
        with self.assertRaises(ValueError):
            target_sets([2], [True, False], pct=True)
