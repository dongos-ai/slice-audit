"""Private marked-plan receipts. All models, orders and bits are synthetic."""

from dataclasses import asdict, replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from src.least import audit_least
from src.receipt import LeastReceipt


def encode(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def forbidden(*args, **kwargs):
    raise AssertionError("a new draw or callback was attempted")


class Receipt(unittest.TestCase):
    def session(self, anchor, record):
        # The first task has a unique minimum. The second has a three-way
        # tie and a residual group which must never win.
        groups = [[1, 1, 2, 0, 0, 2, 3], [2, 1, 0, 2, 1, 0, 3, 3]]
        root = "private-model-α"
        reports, charges = [], []
        choices = {
            (root, None, None): "trial",
            (root, "block", (0, 1)): "retry",
            (root, "block", (1, 2)): "improved",
            ("improved", "ship", (2, 0)): "regression",
            ("improved", "block", (0, 2)): "successor",
        }
        closed = False

        def choose(old, votes):
            self.assertFalse(closed)
            self.assertEqual(len(votes), len(reports))
            return choices[old, votes[-1] if votes else None, reports[-1] if reports else None]

        def announce(marks):
            self.assertFalse(closed)
            reports.append(marks)

        def score(name, ids):
            self.assertFalse(closed)
            self.assertFalse(ids.flags.writeable)
            good = name in (root, "improved", "successor")
            charges.append([name, ids.tolist(), str(int(good)) * len(ids)])
            return np.full(len(ids), good, dtype=bool)

        options = {} if not record else {"record": True}
        with (
            patch("src.difference.randbelow", side_effect=lambda n: n - 1),
            patch("src.least.randbelow", side_effect=[0, 1, 1, 2, 2, 0, 0, 2, 1, 1]),
        ):
            result = audit_least(
                (7, 8),
                root,
                5,
                choose,
                score,
                groups=groups,
                count=3,
                depth=3,
                anchor=anchor,
                disclose=announce,
                **options,
            )
        closed = True
        offers = result.offers if record else result
        self.assertIsInstance(offers, tuple)
        self.assertEqual(
            [r.audit.outcome for r in offers], ["block", "block", "ship", "block", "ship"]
        )
        self.assertEqual(reports, [(0, 1), (1, 2), (2, 0), (0, 2), (1, 1)])
        self.assertEqual([r.reference_misses for r in offers], [15, 0, 0, 0, 0])
        # Third plan distinguishes the two policies. The fifth also detects
        # forgetting to reset the stored plan at the third offer's promotion.
        first_ids = [ids[0] for _, ids, _ in charges[1:]]
        self.assertEqual(first_ids, [0, 3, 0, 0, 2] if anchor else [0, 3, 3, 2, 2])
        if record:
            self.assertIsInstance(result, LeastReceipt)
            expected = dict(
                schema=1,
                sizes=[7, 8],
                initial=root,
                count=3,
                depth=3,
                anchor=anchor,
                groups=groups,
                planned=[list(range(7)), list(range(7, 15))],
                marks=reports,
                purchases=charges,
                offers=[asdict(r) for r in offers],
            )
            self.assertEqual(result.to_bytes(), encode(expected))
        return result

    def test_adaptive_choices_exact_log_and_callback_free_replay(self):
        for anchor in (False, True):
            expected = self.session(anchor, False)
            receipt = self.session(anchor, True)
            self.assertEqual(receipt.offers, expected)
            self.assertEqual(repr(receipt), "LeastReceipt()")
            with self.assertRaises(AttributeError):
                receipt.offers = ()
            with (
                patch("src.difference.randbelow", forbidden),
                patch("src.least.randbelow", forbidden),
                patch("numpy.random.default_rng", forbidden),
                patch("secrets.randbelow", forbidden),
            ):
                data = receipt.to_bytes()
                restored = LeastReceipt.from_bytes(data)
                self.assertEqual(restored.to_bytes(), data)
                self.assertEqual(restored.offers, expected)
                self.assertEqual(receipt.replay(), expected)
                self.assertEqual(restored.replay(), expected)
                with self.assertRaises(ValueError):
                    replace(receipt, offers=()).replay()

    def reject(self, data):
        with self.assertRaises(ValueError) as error:
            LeastReceipt.from_bytes(data)
        for private in ("private-model", "PRIVATE", "regression", "1111111111", "999999"):
            self.assertNotIn(private, repr(error.exception))

    def test_reject_noncanonical_or_incomplete_documents(self):
        data = self.session(True, True).to_bytes()
        for raw in (
            data[:-1],
            data + b" ",
            b"\xffPRIVATE",
            b"null",
            b'{"PRIVATE":NaN}',
            b'{"schema":1,' + data[1:],
            bytearray(data),
            data.decode("ascii"),
        ):
            self.reject(raw)
        for key in json.loads(data):
            bad = json.loads(data)
            del bad[key]
            self.reject(encode(bad))

    def test_reject_false_plans_missing_purchases_and_wrong_decisions(self):
        data = self.session(True, True).to_bytes()
        original = json.loads(data)
        purchases = original["purchases"]
        for path, value in (
            (("schema",), True),
            (("PRIVATE",), 1),
            (("count",), 2),
            (("depth",), -1),
            (("sizes", 0), 999999),
            (("groups", 0, 0), 0),
            (("groups", 0, 1), True),
            (("anchor",), False),
            (("anchor",), 1),
            (("planned", 0, 1), 0),
            (("planned", 1, 0), 0),
            (("planned", 0, 0), False),
            (("marks",), original["marks"][:-1]),
            (("marks", 0, 0), 1),
            (("marks", 1, 0), 0),
            (("marks", 1, 1), 3),
            (("marks", 0), [0]),
            (("purchases",), purchases[:-1]),
            (("purchases",), purchases + [purchases[-1]]),
            (("purchases",), purchases[1:]),
            (("purchases", 1, 0), "PRIVATE"),
            (("purchases", 1, 1), list(reversed(range(15)))),
            (("purchases", 1, 1, 0), False),
            (("purchases", 1, 2), "1" * 15),
            (("purchases", 1, 2), "0" * 14),
            (("purchases", 1, 2), "0" * 14 + "2"),
            (("purchases", 1, 2), [0] * 15),
            (("offers", 1, "challenger"), "trial"),
            (("offers", 2, "next_incumbent"), "retry"),
            (("offers", 3, "incumbent"), "trial"),
            (("offers", 3, "reference_misses"), 1),
            (("offers", 0, "audit", "depths"), [8, 7]),
            (("offers", 0, "audit", "rounds"), True),
            (("offers", 0, "audit", "calls"), 14),
            (("offers", 0, "audit", "reason"), "wealth"),
        ):
            with self.subTest(path=path):
                bad = node = json.loads(data)
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                self.reject(encode(bad))

    def test_unqueried_suffix_controls_the_report(self):
        # At the stop only label 0 has been seen. The planned 384-item
        # prefix has 128 zeros and 256 ones, so its unique minimum is 0.
        groups = [[0] * 128 + [1] * 256 + [0] * 128]
        reports = []
        with (
            patch("src.difference.randbelow", side_effect=lambda n: n - 1),
            patch("src.least.randbelow", return_value=0),
        ):
            receipt = audit_least(
                [512],
                "a",
                1,
                lambda *_: "b",
                lambda key, ids: np.full(len(ids), key == "a"),
                groups=groups,
                count=2,
                depth=384,
                disclose=reports.append,
                record=True,
            )
        self.assertEqual(reports, [(0,)])
        self.assertEqual(receipt.offers[0].audit.depths, (128,))
        doc = json.loads(receipt.to_bytes())
        self.assertTrue(all(max(ids) < 128 for _, ids, _ in doc["purchases"]))
        self.assertEqual(receipt.replay(), receipt.offers)
        doc["marks"][0][0] = 1
        self.reject(encode(doc))
        # Reordering just the unread suffix now makes mark 1 consistent.
        # A receipt alone cannot authenticate which plan was originally drawn.
        doc["planned"][0][128:] = reversed(doc["planned"][0][128:])
        self.assertEqual(LeastReceipt.from_bytes(encode(doc)).offers, receipt.offers)

    def test_partial_cache_expands_then_serves_a_repeated_prefix(self):
        # A reusable scoring buffer must be snapshotted before its next use.
        buffer = np.empty(64, dtype=bool)

        def answer(name, ids):
            buffer.fill(name == "a")
            return buffer[: len(ids)]

        with (
            patch("src.difference.randbelow", side_effect=lambda n: n - 1),
            patch("src.least.randbelow", side_effect=[0, 0, 2]),
        ):
            receipt = audit_least(
                [768],
                "a",
                3,
                lambda _, votes: "bcd"[len(votes)],
                answer,
                groups=[[0] * 256 + [1] * 256 + [2] * 256],
                count=3,
                depth=280,
                record=True,
                anchor=True,
            )
        buffer.fill(True)
        doc = json.loads(receipt.to_bytes())
        self.assertEqual(doc["marks"], [[2], [0], [2]])
        self.assertEqual([r.reference_misses for r in receipt.offers], [128, 128, 0])
        purchases = doc["purchases"]
        bought = [i for name, ids, _ in purchases if name == "a" for i in ids]
        self.assertEqual(bought, [*range(128), *range(512, 640)])
        self.assertEqual(LeastReceipt.from_bytes(receipt.to_bytes()).offers, receipt.offers)
        del purchases[4]  # Omit one newly exposed reference batch.
        self.reject(encode(doc))

    def test_failed_score_aborts_without_disclosure_or_retry(self):
        seen = []

        def malformed(name, ids):
            seen.append(name)
            return np.ones(len(ids), dtype=np.int64)

        with self.assertRaises(ValueError):
            audit_least(
                [2],
                "a",
                1,
                lambda *_: "b",
                malformed,
                groups=[[0, 1]],
                count=2,
                depth=1,
                record=True,
                disclose=forbidden,
            )
        self.assertEqual(seen, ["a"])

    def test_private_draws_only_and_failures_before_callbacks(self):
        for change in ({"record": 1}, {"record": True, "seeds": [10, 11]}):
            with self.assertRaises(ValueError):
                audit_least(
                    [2], "a", 1, forbidden, forbidden, groups=[[0, 1]], count=2, depth=1, **change
                )


if __name__ == "__main__":
    unittest.main()
