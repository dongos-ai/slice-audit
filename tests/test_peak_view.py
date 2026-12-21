"""Check what a viewer can infer from each prefix without generated studies."""

from html.parser import HTMLParser
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import peak_view as view
from scripts.peak_certificate import solve


class Controls(HTMLParser):
    def __init__(self, page):
        super().__init__()
        self.fields = {}
        self.choices = {}
        self.selected = {}
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            name = attrs["id"]
            if name in self.fields:
                raise ValueError("duplicate element " + name)
            self.fields[name] = attrs
        if tag == "select":
            self.current = attrs["id"]
            self.choices[self.current] = []
        if tag == "option":
            self.choices[self.current].append(attrs["value"])
            if "selected" in attrs:
                self.selected[self.current] = attrs["value"]


def cache_fixture():
    # Cold starts are per run. Across these five distinct checkpoints,
    # the two-slot online cache incurs one reload. Foresight eliminates it.
    runs, bills = [], []
    for name, n, record, lazy, lru, opt in (
        ("a", 3, 322, 320, [5, 4, 3], [5, 3, 3]),
        ("b", 2, 130, 129, [2, 2, 2], [2, 2, 2]),
    ):
        prices = dict(
            record=dict(paid=record, switches=n - 1),
            lazy=dict(paid=lazy, switches=lru[0] - 1),
        )
        bills.append(
            dict(
                run=name,
                record=dict(models=n, **prices["record"]),
                lazy=dict(models=n, lru=lru, opt=opt, **prices["lazy"]),
            )
        )
        runs.append(dict(name=name, steps=list(range(n)), prices=prices))
    totals = dict(record=dict(paid=452, switches=3), lazy=dict(paid=449, switches=5))
    data = dict(
        record=452,
        lazy=449,
        first_loads=5,
        answers=3,
        switches=2,
        extra=dict(lru=[2, 1, 0], opt=[2, 0, 0]),
        runs=bills,
    )
    return data, runs, totals


def fixture(sizes, counts, local):
    steps = list(range(100, 100 + len(counts)))
    order = tuple(sorted(range(len(sizes)), key=sizes.__getitem__))
    hits = [
        bytes(j < c for n, c in zip(sizes, row, strict=True) for j in range(n))
        for row in counts
    ]
    receipt = solve(sizes, counts)
    main = {}
    totals = {}
    for policy in view.p.POLICIES:
        rows = view.p.replay(sizes, hits, policy, order, 1)
        main[policy] = rows
        totals[policy] = view.p.compare_rows(
            "tiny", hits, sizes, receipt["accepted"], rows, order, 1, policy, True
        )
    archive = dict(steps=steps, audits={"main": main}, local=local, receipt=receipt)
    verified = dict(
        name="tiny",
        offers=len(steps) - 1,
        minimum=receipt["paid"],
        methods={"main": totals},
        available=dict(missing=[], extra=[]),
    )
    return steps, hits, archive, verified, sizes, order


class PeakView(unittest.TestCase):
    def test_rejection_can_keep_a_higher_score_out_of_the_peak_history(self):
        counts = [(35, 30), (34, 30), (33, 34), (35, 31)]
        run = view.trajectory(*fixture((35, 34), counts, [0, 1, 2]))
        first, only_local, only_peak = run["offers"]
        self.assertEqual(first["leaders"], [0, 0])
        self.assertEqual((only_local["local"], only_local["peak"]), (None, 0))
        self.assertEqual(only_local["current"], 1)
        self.assertEqual((only_peak["local"], only_peak["peak"]), (1, None))
        self.assertEqual(only_peak["current"], 2)
        self.assertEqual(only_peak["leaders"], [0, 0])  # Earliest tied leader.

    def test_later_reference_read_cannot_change_earlier_exhibit(self):
        args = fixture((2,), [(1,), (1,), (0,)], [0, 1])
        run = view.trajectory(*args)
        first, second = run["offers"]
        self.assertEqual(first["prior"], [[0, 2]])
        self.assertEqual(first["evidence"], [[1, 1, 1, 1]])
        self.assertEqual(second["prior"], [[1, 1]])
        self.assertEqual(second["evidence"], [[2, 0, 1, 1]])
        self.assertEqual(run["totals"]["lazy"]["reference_paid"], 1)
        # Remove the decisive answer while keeping the arithmetic consistent.
        bad = args[2]["audits"]["main"]["lazy"][1]
        bad["depths"][2][0] -= 1
        bad["paid"] -= 1
        with self.assertRaisesRegex(ValueError, "uncertified blocker"):
            view.trajectory(*args)

    def test_build_requires_exact_verification_before_reading_data(self):
        root = Path("unused")
        with patch.object(view.p, "verify", side_effect=ValueError("invalid study")) as verify:
            with self.assertRaisesRegex(ValueError, "invalid study"):
                view.build(root)
        verify.assert_called_once_with(root, exact=True)

    def test_residency_comes_from_the_same_verified_root(self):
        root = Path("unused")
        with (
            patch.object(view.p, "verify", return_value={}),
            patch.object(view.verify_record, "verify", return_value={}),
            patch.object(
                view.verify_residency, "verify", side_effect=ValueError("invalid requests")
            ) as check,
        ):
            with self.assertRaisesRegex(ValueError, "invalid requests"):
                view.build(root)
        check.assert_called_once_with(root)

    def test_residency_keeps_first_loads_separate_and_can_reverse_the_choice(self):
        report, runs, totals = cache_fixture()
        display = view.residency(report, runs, totals)
        self.assertEqual(display, dict(first=5, lru=[2, 1, 0], opt=[2, 0, 0]))
        # At switch price one and load price ten, compare absolute bills
        # with the signed advantage shown in the two-slot exhibit.
        baseline = 452 + 3 + 5 * 10
        for policy, want in (("lru", -9), ("opt", 1)):
            loads = display["first"] + display[policy][1]
            self.assertEqual(baseline - (449 + 5 + loads * 10), want)

    def test_reject_reordered_runs_and_altered_costs(self):
        report, runs, totals = cache_fixture()
        with self.assertRaisesRegex(ValueError, "run mismatch"):
            view.residency(report, runs[::-1], totals)
        with self.assertRaises(ValueError):
            view.residency(report, runs[1:], totals)
        for field in ("paid", "switches", "models"):
            report, runs, totals = cache_fixture()
            report["runs"][0]["lazy"][field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                view.residency(report, runs, totals)
        for field in ("record", "lazy", "answers", "first_loads", "switches"):
            report, runs, totals = cache_fixture()
            report[field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                view.residency(report, runs, totals)

    def test_reject_changed_reloads_even_when_endpoints_agree(self):
        for values in ([2, 0, 0], [2, True, 0], [2, 1, 0, 0]):
            report, runs, totals = cache_fixture()
            report["extra"]["lru"] = values
            with self.subTest(values=values), self.assertRaises(ValueError):
                view.residency(report, runs, totals)
        report, runs, totals = cache_fixture()
        report["extra"]["opt"][1] = 2
        report["runs"][0]["lazy"]["opt"][1] = 5
        with self.assertRaisesRegex(ValueError, "offline bound"):
            view.residency(report, runs, totals)

    def test_independent_slot_prices_and_accessible_default_example(self):
        html = Controls(view.render({}))
        self.assertEqual(html.choices["cachePanel"], ["additional", "development"])
        self.assertEqual(html.choices["cacheSwitch"], ["0", "1", "2"])
        self.assertEqual(html.choices["cacheLoad"], ["1", "10", "100", "1000"])
        self.assertEqual(html.selected["cacheSwitch"], "1")
        self.assertEqual(html.selected["cacheLoad"], "100")
        self.assertEqual(html.fields["slots"]["value"], "3")
        self.assertEqual(html.fields["slots"]["min"], "1")
        self.assertEqual(html.fields["slots"]["aria-describedby"], "cacheLimit")
        self.assertEqual(html.fields["residency"]["aria-labelledby"], "cacheTitle")
        self.assertEqual(html.fields["visits"]["aria-labelledby"], "visitTitle")
        for name in ("slotDown", "slotUp"):
            self.assertIn("aria-label", html.fields[name])
        for name in ("lruNet", "optNet", "cacheVerdict", "cacheLedger", "cacheReset", "cost"):
            self.assertIn(name, html.fields)

    def test_offline_deterministic_template_with_safe_embedded_json(self):
        data = {"name": "</script><script>alert(1)</script>"}
        output = view.render(data)
        self.assertEqual(output, view.render(data))
        self.assertNotIn("__DATA__", output)
        self.assertNotIn(data["name"], output)
        self.assertEqual(output.count("</script>"), 1)
        self.assertNotIn("<script src=", output)
        for marker in ("run", "offer", "step", "task", "traceChart", "ledger", "criterion"):
            self.assertIn(f'id="{marker}"', output)


if __name__ == "__main__":
    unittest.main()
