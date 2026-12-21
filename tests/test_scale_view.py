"""Ensure the two timed arms are presented as separate paid trials."""

import json
import unittest

from scripts.scale_view import overlap, render


class PairedDisplay(unittest.TestCase):
    def test_ordered_mask_does_not_imply_same_order(self):
        u = dict(batches=[[4, 2], [0]], questions=3)
        r = dict(batches=[[0, 1, 4]], questions=3)
        self.assertEqual(overlap(u, r, 5), "BRU.B")
        self.assertEqual(overlap(r, u, 5), "BUR.B")
        self.assertEqual(overlap(r, r, 5), "BB..B")
        for invalid in ([[4, 4, 0]], [[4, 5, 1]], [[0, 2, -1]], [[True, 4, 2]], [[4]]):
            with self.assertRaises(ValueError):
                overlap(u, r | dict(batches=invalid), 5)

    def test_payload_is_inert_and_standalone(self):
        example = {"sentinel": "</script>"}
        page = render(example)
        self.assertNotIn("fetch(", page)
        self.assertNotIn("__DATA__", page)
        self.assertNotIn('"</script>"', page)
        self.assertEqual(
            json.JSONDecoder().raw_decode(page.split("const data = ", 1)[1])[0], example
        )
        self.assertIn('href="#draws"', page)
        self.assertIn('for="draw"', page)
        self.assertIn('role="status" aria-atomic="true" id="drawNote"', page)
        for key in (
            "draws",
            "draw",
            "drawVotes",
            "drawBill",
            "firstError",
            "drawLog",
            "allChoices",
        ):
            self.assertEqual(page.count(f'id="{key}"'), 1)
