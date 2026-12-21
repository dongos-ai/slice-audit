"""Checks for the portable audit launcher. All actual studies are read-only."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
import unittest
from unittest.mock import patch

import verify_all as runner


class EvidenceLauncher(unittest.TestCase):
    def test_priority_and_flags(self):
        scripts = [name for name, _ in runner.CHECKS]
        self.assertTrue(set(runner.EXACT_FIRST) < set(scripts))
        self.assertEqual(len(set(runner.EXACT_FIRST)), len(runner.EXACT_FIRST))
        with patch.object(runner.subprocess, "run") as launch:
            for name in scripts:
                for exact in (False, True):
                    runner.run_one(name, exact)
                    cmd = launch.call_args.args[0]
                    self.assertEqual(cmd[1:6], ["-B", "-S", "-X", "utf8", name])
                    self.assertEqual("--exact" in cmd, exact and name in runner.EXACT_FIRST)
                    self.assertEqual(launch.call_args.kwargs["cwd"], runner.ROOT)

    def test_all_run_once_with_bounded_parallelism_in_report_order(self):
        first = runner.EXACT_FIRST[0]
        sample = (("a", "A"), ("b", "B"), (first, "Slow"), ("d", "D"))
        gate, lock, calls = Barrier(2, timeout=10), Lock(), []

        def child(filename, exact):
            with lock:
                calls.append((filename, exact))
            gate.wait()
            return filename

        with (
            patch.object(runner, "CHECKS", sample),
            patch.object(runner, "run_one", side_effect=child),
            patch.object(runner, "ThreadPoolExecutor", wraps=runner.ThreadPoolExecutor) as pool,
        ):
            events = list(runner.checked_results(2, True))
        pool.assert_called_once_with(max_workers=2)
        self.assertEqual(events, [(name, label, name) for name, label in sample])
        self.assertCountEqual(calls, [(name, True) for name, _ in sample])
        self.assertIn((first, True), calls[:2])

    def test_failure_receipt_survives_other_successes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(3):
                (root / f"{i}.py").write_text(
                    f"print('report {i}')\nraise SystemExit({int(i != 1)})\n", encoding="utf8"
                )
            checks = tuple((f"{i}.py", str(i)) for i in range(3))
            for jobs in (1, 2):
                out = io.StringIO()
                with (
                    patch.object(runner, "ROOT", root),
                    patch.object(runner, "CHECKS", checks),
                    patch.object(runner, "locks", return_value=1),
                    patch.object(runner.sys, "argv", ["verify_all.py", "--jobs", str(jobs)]),
                    redirect_stdout(out),
                    self.assertRaisesRegex(SystemExit, "0[.]py, 2[.]py"),
                ):
                    runner.main()
                self.assertIn("report 0", out.getvalue())
                self.assertNotIn("report 1", out.getvalue())
                self.assertIn("report 2", out.getvalue())
                self.assertIn("(1.py)", out.getvalue())

    def test_reject_empty_or_repeated_checks_and_invalid_worker_count(self):
        for sample in ((), (("a", ""), ("a", ""))):
            with patch.object(runner, "CHECKS", sample), self.assertRaises(ValueError):
                list(runner.checked_results(2, True))
        with (
            patch.object(runner.sys, "argv", ["verify_all.py", "--jobs", "0"]),
            redirect_stderr(io.StringIO()),
            patch.object(runner, "locks") as locks,
            self.assertRaises(SystemExit),
        ):
            runner.main()
        locks.assert_not_called()

    def test_bad_design_stops_before_any_job(self):
        with (
            patch.object(runner.sys, "argv", ["verify_all.py", "--exact", "--jobs", "2"]),
            patch.object(runner, "locks", side_effect=ValueError("changed protocol")),
            patch.object(runner, "run_one") as launch,
            self.assertRaisesRegex(ValueError, "changed protocol"),
        ):
            runner.main()
        launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
