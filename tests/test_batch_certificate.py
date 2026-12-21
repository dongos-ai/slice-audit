"""A purchase order can be untrusted. Recheck its exact answers and concluding prices."""

from copy import deepcopy
from hashlib import sha256
from itertools import product
from unittest import TestCase

from scripts.batch_certificate import bounds, certificate
from verify_peaks import plain


def example(bits):
    # B is a logged blocker. Before any purchases A can tie, and would win that tie.
    run = dict(name="r", models=["1", "2"], offers=[[2228, [2037, 1], [0, 64], 1]])
    log = dict(sizes=[2100, 64], order=[1, 0], batch=64, runs=[run])
    receipt = dict(
        logger="tiny",
        panel="fit",
        order=[1, 0] if any(bits) else [0, 1],
        total=2228,
        extra=64,
        requests=[[0, 0, 0]],
        calls_sha256=sha256(
            (plain([0, "2", 0, 64, "".join(map(str, bits))]) + "\n").encode("ascii")
        ).hexdigest(),
    )
    return log, receipt


class PrefixAudit(TestCase):
    def test_each_prefix_against_every_completion(self):
        for n in range(2, 8):
            for b in range(1, n + 1):
                for q in range(1, n + 1):
                    worlds = {}
                    for seq in product((0, 1), repeat=n):
                        observed = []
                        for start in range(0, n, b):
                            end = min(n, start + b)
                            key = (end, sum(seq[:end]))
                            observed.append(key)
                            if key[1] >= q or key[1] + n - end < q:
                                break
                        i = 0 if key[1] >= q else 1
                        for prefix in observed:
                            known = worlds.setdefault(prefix, [None, None])
                            known[i] = min(known[i] or end, end)
                    for key, expected in worlds.items():
                        self.assertEqual(bounds(n, b, q, *key), tuple(expected))

    def test_one_batch_can_prove_a_winner_before_another_task_finishes(self):
        for value in (0, 1):
            bits = bytes([value] * 64)
            log, receipt = example(bits)
            queries = []

            def answer(*args):
                queries.append(args)
                return bits

            result = certificate(log, receipt, answer)
            self.assertEqual(queries, [(0, "2", 0, 64)])
            self.assertEqual(result["order"], receipt["order"])
            self.assertEqual(result["partial"], value)
            self.assertEqual(result["partial_paid"], 64 * value)
            self.assertEqual(result["total"], 2228)

    def test_wrong_tie_payment_identity_or_repeated_resolved_prefix(self):
        bits = bytes(64)
        log, receipt = example(bits)
        for k, v in (
            ("extra", 0),
            ("total", 2229),
            ("order", [1, 0]),
            ("calls_sha256", "0" * 64),
            ("requests", [[0, 0, 1]]),
            ("requests", [[0, 0, 0]] * 2),
            ("requests", [[0, True, 0]]),
            ("requests", [[0, 1, 0]]),
        ):
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                certificate(log, {**receipt, k: v}, lambda *args: bits)
        with self.assertRaises(ValueError):
            certificate(log, receipt, lambda *args: bytes([1] * 64))

    def test_no_query_cannot_settle_the_optimistic_tie(self):
        log, receipt = example(bytes(64))
        empty = deepcopy(receipt)
        empty.update(requests=[], extra=0, calls_sha256=sha256().hexdigest())
        with self.assertRaisesRegex(ValueError, "unknown bit"):
            certificate(log, empty, lambda *_: self.fail("unexpected answer"))
