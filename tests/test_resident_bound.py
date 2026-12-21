"""Compare the interval bound with explicit demand-paging state transitions."""

from itertools import combinations
import unittest

from scripts.resident_bound import minimum, warm_slots


def cache_dp(visits, slots):
    # Enumerate every subset of old residents that can stay alongside the
    # requested model. Any further eviction can wait until the next request.
    states = {frozenset(): 0}
    for requested in visits:
        following = {}
        for resident, cost in states.items():
            paid = cost + int(requested not in resident)
            other = resident - {requested}
            for n in range(min(len(other) + 1, slots)):
                for kept in combinations(other, n):
                    new = frozenset((*kept, requested))
                    if new not in following or paid < following[new]:
                        following[new] = paid
        states = following
    return min(states.values())


def traces(limit, prefix=()):
    """All compressed traces up to renaming, numbering IDs by first visit."""
    yield prefix
    if len(prefix) < limit:
        for model in range(max(prefix, default=-1) + 2):
            if not prefix or model != prefix[-1]:
                yield from traces(limit, (*prefix, model))


class ResidentBound(unittest.TestCase):
    def test_every_trace_through_seven_visits(self):
        for visits in traces(7):
            distinct = len(set(visits))
            with self.subTest(visits=visits):
                self.assertEqual(minimum(visits, 1), len(visits))
                first_warm = 0
                for k in range(1, distinct + 2):
                    expected = cache_dp(visits, k)
                    self.assertEqual(minimum(iter(visits), k), expected, (visits, k))
                    if visits and expected == distinct and not first_warm:
                        first_warm = k
                self.assertEqual(warm_slots(iter(visits)), first_warm)

    def test_no_bypass_on_a_single_use_request(self):
        visits = [0, 1, 2, 0, 1]
        # Bypassing model 2 would falsely save one load with two slots.
        self.assertEqual(minimum(visits, 2), 4)
        self.assertEqual(warm_slots(visits), 3)
        self.assertEqual(minimum(visits, 3), 3)

    def test_endpoints_do_not_occupy_spare_capacity(self):
        visits = [8, 4, 8, 4, 8, 9, 8]
        self.assertEqual(warm_slots(visits), 2)
        self.assertEqual(minimum(visits, 2), 3)
        self.assertEqual(minimum([0, 1, 2, 0, 1, 2], 2), 4)

    def test_latest_compatible_lane_preserves_the_long_interval(self):
        # Interiors [1,2], [2,3], [5,5], [3,6] arrive in that order.
        # Placing [5,5] after [1,2] instead of [2,3] wastes a slot.
        visits = [0, 1, 2, 0, 1, 3, 1, 2]
        self.assertEqual(cache_dp(visits, 3), 4)
        self.assertEqual(minimum(visits, 3), 4)
        self.assertEqual(warm_slots(visits), 3)

    def test_empty_sparse_and_large_inputs_use_only_observed_ids(self):
        self.assertEqual(minimum([], 1), 0)
        self.assertEqual(warm_slots([]), 0)
        self.assertEqual(warm_slots([7, 71, 777]), 1)
        visits = [10**20, 0, 10**20]
        self.assertEqual(minimum(visits, 10**20), 2)
        self.assertEqual(warm_slots(visits), 2)

    def test_invalid_slots_ids_and_uncompressed_visits(self):
        for k in (True, 0, -1, 1.5, None):
            with self.subTest(k=k), self.assertRaises(ValueError):
                minimum([], k)
        for visits in (None, "01", {1, 2}, {0: 1}, [1, 1], [0, -1], [True], [1.0]):
            with self.subTest(visits=visits):
                with self.assertRaises(ValueError):
                    minimum(visits, 2)
                with self.assertRaises(ValueError):
                    warm_slots(visits)
