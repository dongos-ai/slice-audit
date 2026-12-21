"""Independent item-level oracle for minimum certificates of a whole verdict path."""

from functools import lru_cache
from itertools import product
import unittest

from scripts.peak_certificate import solve


class PeakCertificate(unittest.TestCase):
    def check_small(self, sizes, counts, drops=None):
        offered = list(counts)
        answer = solve(sizes, offered) if drops is None else solve(sizes, offered, drops)
        tolerance = drops if drops is not None else tuple(3 * n // 100 for n in sizes)
        self.assertIs(type(answer["paid"]), int)
        for field in ("positive", "negative"):
            rows = answer[field]
            self.assertIs(type(rows), list)
            self.assertEqual(len(rows), len(counts))
            for row in rows:
                self.assertIs(type(row), list)
                self.assertEqual(len(row), len(sizes))

        # Number the individual bits by model, task, item. Within each cell
        # the true ones come first. Relabeling items leaves the path unchanged.
        width = truth = shown = 0
        cells = []
        for i, row in enumerate(counts):
            cells.append([])
            for t, (size, correct) in enumerate(zip(sizes, row, strict=True)):
                yes, no = answer["positive"][i][t], answer["negative"][i][t]
                self.assertIs(type(yes), int)
                self.assertIs(type(no), int)
                self.assertTrue(0 <= yes <= correct and 0 <= no <= size - correct)
                cells[i].append(((1 << size) - 1) << width)
                truth |= ((1 << correct) - 1) << width
                shown |= ((1 << yes) - 1) << width
                shown |= ((1 << no) - 1) << (width + correct)
                width += size
        self.assertLessEqual(width, 12)
        self.assertEqual(answer["paid"], shown.bit_count())

        @lru_cache(maxsize=None)
        def census(bits):
            score = [[(bits & mask).bit_count() for mask in row] for row in cells]
            accepted = [0]
            for i in range(1, len(score)):
                # Compare with every accepted predecessor on every task.
                if all(
                    score[i][t] + drop >= score[j][t]
                    for j in accepted
                    for t, drop in enumerate(tolerance)
                ):
                    accepted.append(i)
            return tuple(accepted)

        expected = census(truth)
        self.assertEqual(answer["accepted"], list(expected))

        def forces(revealed):
            # Every completion is a flip of some subset of the hidden bits.
            hidden = ((1 << width) - 1) ^ revealed
            flip = hidden
            while True:
                if census(truth ^ flip) != expected:
                    return False
                if flip == 0:
                    return True
                flip = (flip - 1) & hidden

        self.assertTrue(forces(shown), "the supplied receipt leaves an alternative verdict path")
        # At most 3**width pairs of revealed subsets and compatible assignments.
        optimum = min(mask.bit_count() for mask in range(1 << width) if forces(mask))
        self.assertEqual(answer["paid"], optimum)
        return answer

    def test_every_two_task_two_offer_panel(self):
        for counts in product(tuple(product((0, 1), repeat=2)), repeat=3):
            with self.subTest(counts=counts):
                self.check_small((1, 1), list(counts))

    def test_reuse_one_positive_across_two_rejections(self):
        one = self.check_small((2,), [(1,), (0,)])
        two = self.check_small((2,), [(1,), (0,), (0,)])
        self.assertEqual(two["accepted"], [0])
        self.assertEqual(two["positive"], [[1], [0], [0]])
        self.assertEqual(two["negative"], [[0], [2], [2]])
        self.assertEqual((one["paid"], two["paid"]), (3, 5))

    def test_choose_a_common_witness_when_several_can_block(self):
        # The middle rejection requires task zero. The others can use either
        # task, but opening a second reference would charge an extra bit.
        answer = self.check_small((1, 1), [(1, 1), (0, 0), (0, 1), (0, 0)])
        self.assertEqual(answer["paid"], 4)
        self.assertEqual(answer["positive"][0], [1, 0])

    def test_distinct_historical_peaks_and_ignored_rejected_highs(self):
        # The second model passes exactly at the drop limit. The following
        # two blocks use peaks held by different accepted predecessors.
        answer = self.check_small((2, 1), [(2, 0), (1, 1), (0, 1), (1, 0)], (1, 0))
        self.assertEqual(answer["accepted"], [0, 1])
        ignored = self.check_small((1, 2), [(1, 0), (0, 2), (1, 0)], (0, 0))
        self.assertEqual(ignored["accepted"], [0, 2])

    def test_default_three_percent_first_integer_boundary(self):
        # With one offer, blocking requires revealed reference successes
        # plus challenger failures to exceed size + drop. Passing requires
        # challenger successes plus reference failures to reach size - drop.
        for size, accepted, paid in [(33, [0], 34), (34, [0, 1], 33)]:
            result = solve((size,), [(size,), (size - 1,)])
            self.assertEqual(result["accepted"], accepted)
            self.assertEqual(result["paid"], paid)
            if accepted == [0]:
                self.assertEqual(result["positive"], [[size], [0]])
                self.assertEqual(result["negative"], [[0], [1]])
            else:
                self.assertEqual(result["positive"], [[0], [size - 1]])
                self.assertEqual(result["negative"], [[0], [0]])


if __name__ == "__main__":
    unittest.main()
