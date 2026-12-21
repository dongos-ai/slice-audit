"""Tiny hand-priced paths for the exchange diagnostic."""

from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import unittest
from unittest.mock import patch

from scripts import anchor_cross as cross
from verify_least import Marked


class Crossing(unittest.TestCase):
    words = (bytes([0, 1, 2, 1, 0, 2]),)
    marks = [(0,), (1,), (2,), (0,)]

    def setUp(self):
        # At depth four successive uses ABCB, BACA, CABA, ACBC.
        # Anchor uses ABCB, BACA, CBAB, ABCB. The unions cost 6 and 5.
        self.left = [cross.Stop("0", (4,), False, p) for p in (8, 5, 4, 5)]
        self.right = self.left[:3] + [replace(self.left[3], paid=4)]

    def price(self):
        return cross.price(self.left, self.right, self.words, self.marks)

    def test_same_depths_different_union(self):
        row = self.price()
        self.assertEqual([row[k] for k in ("LL", "LA", "AL", "AA")], [22, 21, 22, 21])
        self.assertEqual(cross.attribution(row), (1, 0))
        self.assertEqual(row["word_diff"], 2)
        self.assertEqual(row["prior_block_A"], 2)
        self.assertEqual(row["matched"], 4)
        self.assertEqual(row["matched_depth"], 0)
        self.assertEqual(row["matched_bill"], 1)
        self.assertEqual(row["trial_verdict_diff"], 0)

    def test_depth_change_prices_both_switch_orders(self):
        # Buying all six at the end erases the saving from exchanging labels.
        self.right[3] = replace(self.right[3], depths=(6,), paid=7)
        row = self.price()
        self.assertEqual([row[k] for k in ("LL", "LA", "AL", "AA")], [22, 21, 24, 24])
        self.assertEqual(cross.attribution(row), (Fraction(1, 2), Fraction(-5, 2)))
        self.assertEqual(row["matched_both"], 1)

    def test_promotion_changes_the_frozen_reference_and_resets_cache(self):
        # The promoted challenger only owns BACA. On the last offer it
        # must pay for a second B, even though the old incumbent had it.
        self.right[1] = replace(self.right[1], ship=True)
        self.right[2] = replace(self.right[2], ref="2")
        self.right[3] = replace(self.right[3], ref="2", paid=5)
        row = self.price()
        self.assertEqual([row[k] for k in ("LL", "LA", "AL", "AA")], [22, 21, 22, 22])
        self.assertEqual(row["trial_verdict_diff"], 1)
        self.assertEqual(row["matched"], 2)
        self.assertEqual(row["word_diff"], 1)
        self.assertEqual(row["prior_block_A"], 1)

    def test_promotion_can_inherit_different_words(self):
        self.right[2] = replace(self.right[2], ship=True)
        self.right[3] = replace(self.right[3], ref="3")
        row = self.price()
        self.assertEqual(row["word_diff"], 2)
        self.assertEqual(row["block_word_diff"], 1)
        self.assertEqual(row["matched"], 3)

    def test_identity_and_residual_charge(self):
        words = (bytes((3, 0, 1, 2, 0, 1, 2)),)
        stops = [cross.Stop("0", (1,), False, p) for p in (2, 1, 1)]
        with patch.object(cross, "GROUPS", 3):
            row = cross.price(stops, stops, words, [(1,)] * 3)
        self.assertEqual(row["word_diff"], 0)
        self.assertEqual(row["prior_block_A"], 1)
        self.assertEqual(row["AA"], 4)

    def test_reconstructs_public_draw_with_ties_and_remainder(self):
        order = [0, 2, 4, 3, 1, 5, 6]
        with (
            patch.object(cross.v, "draw", return_value=[order]) as draw,
            patch.object(cross, "GROUPS", 3),
            patch.object(cross, "PREFIX", 4),
        ):
            words, marks = cross.schedule("tiny", 2, 5)
        draw.assert_called_once_with("tiny", 2, "all")
        model = Marked(order, groups=3, prefix=4)
        self.assertEqual(words, (model.word,))
        self.assertIn(marks[0][0], (0, 2))
        for i, mark in enumerate(marks):
            key = f"chain-1/release/tiny/2/{i}".encode()
            model.offer(int.from_bytes(sha256(key).digest()[:16], "big"), 0)
            self.assertEqual(mark, (model.mark,))

    def test_rejects_bad_diagonal_and_missing_offer(self):
        self.right[3] = replace(self.right[3], paid=5)
        with self.assertRaisesRegex(ValueError, "AA diagonal"):
            self.price()
        self.right.pop()
        with self.assertRaisesRegex(ValueError, "unpaired"):
            self.price()

    def test_rejects_stale_reference(self):
        rows = [
            dict(
                run="a",
                rep="0",
                policy="shared",
                offer=str(i),
                ref="1",
                step=str(i + 2),
                decision="ship",
            )
            for i in range(2)
        ]
        with self.assertRaisesRegex(ValueError, "identity"):
            cross.read_path(iter(rows), "a", 0, "shared", [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
