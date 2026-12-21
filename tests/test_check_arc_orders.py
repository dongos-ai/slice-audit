"""Independent request reconstruction for the live one-model comparison."""

from hashlib import sha256
from itertools import product
import unittest

import numpy as np

from scripts.check_arc_orders import check_orders, orders


def numpy_orders(rep, marker, sizes):
    text = f"chain-1/pythia-2.8b-arc/{rep}/{marker}".encode()
    seed = int(sha256(text).hexdigest()[:32], 16)
    return [
        (np.random.default_rng([seed, g]).permutation(n) + sum(sizes[:g])).tolist()
        for g, n in enumerate(sizes)
    ]


def archive(parts):
    ids = [item for _, group in parts for item in group]
    return {
        "step": np.array([int(k) for k, _ in parts], np.int32),
        "width": np.array([len(group) for _, group in parts], np.int32),
        "ids": np.array(ids, np.int32),
        "pred": np.zeros(len(ids), np.uint8),
    }


class IndependentOrders(unittest.TestCase):
    sizes = (1, 7, 11)
    keys = ("138000", "139000", "140000")
    depths = ((1, 3, 9), (1, 7, 6))

    def test_real_permutation_sizes_against_numpy(self):
        for rep, marker in product((0, 1, 31), ("all", 0, 4)):
            with self.subTest(rep=rep, marker=marker):
                sizes = (1172, 2376)
                self.assertEqual(list(orders(rep, marker, sizes)), numpy_orders(rep, marker, sizes))

    def fixture(self, arm, rep):
        # Hand-expand two edges at batch 3 and two batches per window.
        a, b, c = self.keys
        x, y = [numpy_orders(rep, "all" if arm == "shared" else e, self.sizes) for e in (0, 1)]
        parts = [
            (a, x[0] + x[1][:6] + x[2][:6]),  # Three speculative scores in task 1.
            (b, x[0] + x[1][:3] + x[2][:3]),
            (b, x[2][3:6]),
            (a, x[2][6:]),  # Task 1 retired. Only task 2 needs a second window.
            (b, x[2][6:9]),
        ]
        cached = set(x[0] + x[1][:3] + x[2][:9])
        parts.extend(
            [
                (b, [q for q in y[1][:6] + y[2][:6] if q not in cached]),
                (c, y[0] + y[1][:3] + y[2][:3]),
                (c, y[1][3:6] + y[2][3:6]),
            ]
        )
        if y[1][-1] not in cached:
            parts.append((b, y[1][-1:]))
        parts.append((c, y[1][-1:]))
        return parts

    def check(self, raw, arm="fresh", rep=11, window=2, depths=None):
        check_orders(
            arm,
            rep,
            self.sizes,
            self.keys,
            self.depths if depths is None else depths,
            raw,
            window=window,
            batch=3,
        )

    def test_reference_misses_cross_task_retirement_and_partial_windows(self):
        for arm, rep in product(("fresh", "shared"), (0, 11, 19, 31)):
            with self.subTest(arm=arm, rep=rep):
                self.check(archive(self.fixture(arm, rep)), arm, rep)

    def test_same_set_or_charge_is_insufficient(self):
        parts = self.fixture("fresh", 11)
        raw = archive(parts)
        self.check(raw)
        # Split one candidate request into two without changing order or total work.
        model, ids = parts[1]
        split = [parts[0], (model, ids[:2]), (model, ids[2:]), *parts[2:]]
        bad_order = archive(parts)
        bad_order["ids"][[0, 1]] = bad_order["ids"][[1, 0]]
        wrong_model = archive(parts)
        wrong_model["step"][-1] = int(self.keys[0])
        missing = archive(parts[:-1])
        extra = archive(parts + parts[-1:])
        for bad in (
            archive(split),
            bad_order,
            wrong_model,
            missing,
            extra,
            raw | {"pred": raw["pred"][:-1]},
            raw | {"ids": raw["ids"].astype(np.int16)},
            raw | {"width": raw["width"][1:]},
        ):
            with self.assertRaises(ValueError):
                self.check(bad)
        for change in (
            dict(arm="shared"),
            dict(rep=10),
            dict(window=1),
            dict(depths=((1, 3, 6), (1, 7, 6))),
            dict(depths=((1, 4, 9), (1, 7, 6))),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check(raw, **change)

    def test_no_submission_for_empty_window_and_full_sweep_order(self):
        keys = ("1", "2", "3")
        p = numpy_orders(7, "all", [3])[0]
        parts = [("1", p[:2]), ("2", p[:2]), ("1", p[2:]), ("2", p[2:]), ("3", p[:2]), ("3", p[2:])]
        check_orders("shared", 7, [3], keys, [(3,), (3,)], archive(parts), window=1, batch=2)
        parts.insert(4, ("2", []))
        with self.assertRaises(ValueError):
            check_orders("shared", 7, [3], keys, [(3,), (3,)], archive(parts), window=1, batch=2)
        census = [(k, [0, 1, 2]) for k in keys]
        check_orders("census", 0, [3], keys, [], archive(census))
        with self.assertRaises(ValueError):
            check_orders("census", 0, [3], keys, [], archive(census[::-1]))
        with self.assertRaises(ValueError):
            check_orders("census", 0, [3], keys, [(3,), (3,)], archive(census))
