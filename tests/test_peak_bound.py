"""Independent certificates for the exact high-watermark bit count."""

from copy import deepcopy
from itertools import combinations
import unittest

from scripts.peak_bound import check


def receipt(accepted, positive, negative, proof):
    return dict(
        accepted=accepted,
        positive=positive,
        negative=negative,
        paid=sum(map(sum, positive + negative)),
        proof=proof,
    )


def triangle():
    # Three tasks cover the three pairs AB, BC, AC. A single opening
    # cannot suffice. With no branching, each pair of excess prices
    # must sum to at most one, ruling out a total excess of two.
    scores = [[1, 1, 1], [0, 0, 1], [1, 0, 0], [0, 1, 0]]
    proof = dict(
        cell=[0, 0],
        buy=[1, 2, 1],
        skip=dict(cell=[0, 1], buy=[1, 1, 2], skip=None),
    )
    result = receipt(
        [0],
        [[1, 1, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]],
        proof,
    )
    return [1, 1, 1], scores, result


class Proof(unittest.TestCase):
    def test_branch_bound_against_all_smaller_receipts(self):
        sizes, scores, result = triangle()
        self.assertEqual(check(sizes, scores, result), 5)
        # Enumerate completions directly. A path different from three
        # blocks has a first pass, before which only model zero matters.
        original = sum(scores, [])
        changed = []
        for mask in range(1 << len(original)):
            bits = [v ^ ((mask >> k) & 1) for k, v in enumerate(original)]
            if any(all(bits[i + t] >= bits[t] for t in range(3)) for i in (3, 6, 9)):
                changed.append(mask)
        # Any smaller receipt can be enlarged to four bits.
        for seen in combinations(range(12), 4):
            observed = sum(1 << k for k in seen)
            self.assertTrue(any(not (observed & flip) for flip in changed))

    def test_both_children_and_all_eligible_cells_are_required(self):
        sizes, scores, first = triangle()
        for path, value in (
            ((), [2, 1, 2]),  # ignored A would make this look valid
            (("buy",), [2, 1, 1]),  # bought A has no remaining opening fee
            (("skip", "buy"), [1, 1, 1]),  # valid prices but insufficient bound
            (("skip",), None),  # B and C together still cover all three
            (("skip", "skip"), [1, 2]),  # invalid price length
            (("buy",), [1, 2, True]),
            (("buy",), [-1, 2, 1]),
            (("cell",), [False, 0]),
            (("cell",), [1, 0]),  # a rejected model
            (("cell",), [0, 3]),
            (("skip", "cell"), [0, 0]),  # already skipped
            (("buy",), dict(cell=[0, 0], buy=[1, 2, 1], skip=None)),  # already bought
            ((), dict(cell=[0, 0], buy=[1, 2, 1])),
        ):
            result = deepcopy(first)
            parent = result
            keys = ("proof", *path)
            for key in keys[:-1]:
                parent = parent[key]
            parent[keys[-1]] = value
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                check(sizes, scores, result)

    def test_shared_witness_future_suffix_and_one_bit_gap(self):
        scores = [(90,), (93,), (90,), (88,), (87,)]
        result = receipt(
            [0, 1, 2], [[0], [93], [90], [0], [0]], [[7], [7], [0], [11], [11]], [13, 12]
        )
        self.assertEqual(check((100,), scores, result), 219)
        # Still forces every verdict, but costs 220. Neither an honest
        # lower bound nor inflated prices certify minimality.
        partial = receipt(
            [0, 1, 2], [[0], [92], [90], [0], [0]], [[7], [7], [0], [12], [12]], [13, 12]
        )
        with self.assertRaisesRegex(ValueError, "below receipt"):
            check([100], scores, partial)
        with self.assertRaisesRegex(ValueError, "unfunded"):
            check([100], scores, partial | {"proof": [13, 13]})

    def test_nonrecord_witness_and_tie_at_the_boundary(self):
        nonrecord = receipt([0, 1], [[0], [89], [0]], [[8], [0], [15]], [15])
        self.assertEqual(check([100], [[90], [89], [85]], nonrecord), 112)
        # Passing exactly three below the peak does not lower it.
        peak = receipt([0, 1], [[90], [87], [0]], [[10], [0], [14]], [104])
        self.assertEqual(check([100], [[90], [87], [84]], peak), 201)
        peak["negative"][2][0] -= 1
        peak["paid"] -= 1
        with self.assertRaisesRegex(ValueError, "unproved block"):
            check([100], [[90], [87], [84]], peak)

    def test_capped_suffix_allows_a_different_optimal_receipt(self):
        # The later perfect model has 97 base positives and a fee of 3.
        # A single assignment can spend these three bits on either side.
        scores = [[100], [100], [93]]
        for hits in (97, 98, 100):
            result = receipt([0, 1], [[0], [hits], [0]], [[0], [0], [104 - hits]], [7])
            self.assertEqual(check([100], scores, result), 104)
        # A branch may cost strictly more than the optimum. Buying the
        # initial score already commits 100 extra bits on the left.
        tree = dict(cell=[0, 0], buy=[4], skip=[7])
        self.assertEqual(check([100], scores, result | {"proof": tree}), 104)

    def test_rejection_never_updates_peaks_and_later_models_cannot_witness(self):
        scores = [[2, 0], [1, 2], [2, 0]]
        proof = dict(cell=[0, 0], buy=[1], skip=None)
        result = receipt([0, 2], [[2, 0], [0, 0], [2, 0]], [[0, 2], [1, 0], [0, 0]], proof)
        self.assertEqual(check([2, 2], scores, result, (0, 0)), 7)
        self.assertEqual(check([2, 2], scores, result | {"proof": [3]}), 7)
        with self.assertRaisesRegex(ValueError, "unproved pass"):
            check([2, 2], scores, result | {"negative": [[0, 1], [1, 0], [0, 0]], "paid": 6})

    def test_no_blocks_and_zero_budget(self):
        first = receipt([0], [[0]], [[0]], [])
        self.assertEqual(check([1], [[1]], first), 0)
        free = receipt([0, 1], [[0], [0]], [[0], [0]], [])
        self.assertEqual(check([2], [[2], [0]], free, [2]), 0)
        for proof in (None, [0], dict(cell=[0, 0], buy=[], skip=[])):
            with self.assertRaises(ValueError):
                check([1], [[1]], first | {"proof": proof})

    def test_input_and_receipt_integrity(self):
        sizes, scores, valid = triangle()
        for bad in (
            {"accepted": [False]},
            {"accepted": [0, 1]},
            {"paid": 5.0},
            {"paid": 4},
            {"extra": 0},
            {"negative": [[1, 0, 0], *valid["negative"][1:]], "paid": 6},
            {"positive": [[1, True, 0], *valid["positive"][1:]]},
            {"positive": [[1, 1, 0], [1, 0, 0], *valid["positive"][2:]], "paid": 6},
            {"negative": valid["negative"][1:]},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check(sizes, scores, valid | bad)
        for tasks, rows, drops in (
            ([], [], None),
            ([True, 1, 1], scores, None),
            (sizes, [], None),
            (sizes, [[1, 2, 1], *scores[1:]], None),
            (sizes, [[1, 1], *scores[1:]], None),
            (sizes, scores, [0, 0, False]),
            (sizes, scores, [0, 0, 2]),
        ):
            with self.assertRaises(ValueError):
                check(tasks, rows, valid, drops)
