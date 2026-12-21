"""Independent pricing tests and disclosure checks on a two-task toy panel."""

from copy import deepcopy
import unittest

from scripts.datadecide import archive_root
from scripts.order_prices import costs
from scripts.ordering_report import interval, summarize
import verify_ordering as v


class Transfer(unittest.TestCase):
    def setUp(self):
        self.sizes = (1, 2)
        hits = [bytes(x) for x in ((1, 1, 1), (0, 0, 1), (1, 1, 1))]
        self.run = ("toy", "test", "750M", (1, 4, 6), hits, {})
        self.orders = dict(small=(0, 1), large=(1, 0), greedy=(0, 1), trained=(0, 1))
        self.f = costs(self.sizes, [hits])
        self.details = {m: self.f.details(order)[0] for m, order in self.orders.items()}
        self.packet = dict(run="toy", steps=[1,4,6], audits={})
        for m, (t, _) in self.orders.items():
            first = [0,2] if t else [1,0]
            self.packet["audits"][m] = [
                dict(decision="block", failed_task=t, paid=3+sum(first),
                     switches=1, depths=[[1,2], first]),
                dict(decision="ship", failed_task=None, paid=3,
                     switches=1, depths=[[1,2], first, [1,2]]),
            ]

    def audit(self, packet):
        return v.audit_run(self.run, packet, self.orders, self.details, self.sizes)

    def test_rejections_name_different_tasks(self):
        row = self.audit(self.packet)
        self.assertEqual(row["changed"]["large"], 1)
        self.assertEqual(row["rejections"], 1)
        self.assertEqual(row["paid"]["large"], 8)
        self.assertEqual(row["paid"]["trained"], 7)
        self.assertEqual(v.initial_and_pass(self.sizes, self.run[4], (0,1)), 6)
        prices = v.enumerate_orders(self.f, self.orders)
        self.assertEqual((prices["count"],prices["total"],prices["best"]), (2,15,(0,1)))

    def test_forged_history(self):
        for field, val in (("paid", 3), ("switches", True), ("failed_task", False),
                           ("depths", [[1,2],[0,2]]), ("decision", "ship")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                packet = deepcopy(self.packet)
                packet["audits"]["trained"][0][field] = val
                self.audit(packet)
        self.details["trained"][0] = (2, 0)
        with self.assertRaisesRegex(ValueError, "price"):
            self.audit(self.packet)

    def test_risk_uses_paired_run_mean(self):
        a = self.audit(self.packet)
        b = deepcopy(a)
        b.update(run="a", mix="second", size="1B")
        b["paid"]["trained"] = 101
        b["paid"]["large"] = 100
        result = summarize([a,b])
        self.assertAlmostEqual(result["primary"]["mean"], (1/8-1/100)/2)
        self.assertEqual(result["primary"]["pooled"], 0)
        self.assertEqual(result["interval"], [-.01,.125])
        self.assertFalse(result["material"])
        self.assertEqual(result, summarize([b,a]))
        with self.assertRaises(ValueError):
            summarize([a,a])
        with self.assertRaises(ValueError):
            interval([.05])

    def test_only_pinned_falcon_changes_spelling(self):
        self.assertEqual(archive_root("falcon-with-cc-top-tulu-10p"), "Falcon-with-cc-top-tulu-10p")
        for mix in ("c4","falcon","falcon-with-cc-top-20p", "falcon-with-cc"):
            self.assertEqual(archive_root(mix),mix)

    def test_census_carries_peak_after_smaller_promotion(self):
        self.assertEqual(v.census((100,), [b"\1"*i+b"\0"*(100-i) for i in (100,97,94,98)]),
                         [set(), {0}, set()])


if __name__=="__main__":
    unittest.main()
