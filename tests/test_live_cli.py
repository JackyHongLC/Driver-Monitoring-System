"""Exercise the live warning CLI with synthetic frames and no camera or model access."""
from contextlib import contextmanager, ExitStack, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src import live
from src.distraction.demo import observations
from src.ui.warnings import render
from test_warning_ui import embedded


class LiveCLITest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        self.fatigue = root / "fatigue.pt"
        self.distraction = root / "distraction.pt"
        self.fatigue.touch()
        self.distraction.touch()
        self.output = root / "預警.jsonl"
        self.face = np.zeros((8, 8, 3), dtype=np.uint8)
        self.body = np.ones_like(self.face)
        self.closed = False
        _, distracted, missing = observations(None)

        def eyes(frame, time):
            if frame is not None:
                self.assertIs(frame, self.face)
            boxes = [dict(label="closed_eye", confidence=.95)] if frame is not None else None
            return dict(timestamp_ms=time, valid=frame is not None, detections=boxes)

        def action(frame, time):
            if frame is not None:
                self.assertIs(frame, self.body)
            return dict(missing if frame is None else distracted, timestamp_ms=time)

        @contextmanager
        def cameras(front, side):
            self.assertEqual((front, side), (0, 1))
            try:
                yield object(), object()
            finally:
                self.closed = True

        self.load = stack.enter_context(patch.object(live, "load_predictors", return_value=(eyes, action)))
        self.open = stack.enter_context(patch.object(live, "open_pair", side_effect=cameras))
        self.read = stack.enter_context(patch.object(live, "read_pair"))
        self.read.side_effect = [((t, self.face), (t + 10, self.body)) for t in (9000, 9100, 9200)]

    def cli(self, display=False, bell=False, terminal=False, **options):
        args = dict(front=0, side=1, samples=3, tolerance_ms=10, fatigue=self.fatigue,
                    distraction=self.distraction, eye_ms=100, distraction_ms=200,
                    max_gap_ms=150, min_score=.7, output=self.output)
        args.update(options)
        argv = ["live"]
        if display:
            argv.append("--display")
        if bell:
            argv.append("--bell")
        for key, value in args.items():
            argv.extend(["--" + key.replace("_", "-"), str(value)])
        self.stderr = io.StringIO()
        self.stderr.isatty = lambda: terminal
        self.stdout = io.StringIO()
        with patch("sys.argv", argv), redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return live.main()

    def test_bell_only_for_opted_in_terminal_and_once_per_onset_row(self):
        for bell, terminal, duration, expected in ((False, True, 100, 0), (True, False, 100, 0),
                                                   (True, True, 100, 1), (True, True, 200, 2)):
            with self.subTest(bell=bell, terminal=terminal, duration=duration):
                self.output = self.output.with_name(f"{bell}-{terminal}-{duration}.jsonl")
                self.read.side_effect = [((t, self.face), (t + 10, self.body)) for t in (9000, 9100, 9200)]
                self.assertEqual(self.cli(bell=bell, terminal=terminal, distraction_ms=duration), 0)
                self.assertEqual(self.stderr.getvalue().count("\a"), expected)
                summary = json.loads(self.stderr.getvalue().splitlines()[-1])
                self.assertEqual(summary["warning_starts"], {"closed_eye": 1, "distraction": 1})
                self.assertEqual(summary["bell_requested"], bell)
                self.assertEqual(summary["bell_requests"], expected)
                self.assertNotIn("\a", self.stdout.getvalue())
                self.assertEqual(self.output.read_text(encoding="utf-8"), self.stdout.getvalue())

    def test_display_stop_commits_current_attempt_and_closes_devices(self):
        for skew in (5, 11):
            with self.subTest(skew=skew), patch.object(live, "window") as window:
                self.output = self.output.with_name(f"stop-{skew}.jsonl")
                self.closed = False
                self.read.reset_mock()
                self.read.side_effect = [((9000, self.face), (9000 + skew, self.body))]
                show = window.return_value.__enter__.return_value
                show.return_value = False
                self.assertEqual(self.cli(display=True), int(skew > 10))
                window.assert_called_once_with(True)
                window.return_value.__exit__.assert_called_once()
                self.assertTrue(self.closed)
                self.read.assert_called_once()
                summary = json.loads(self.stderr.getvalue().splitlines()[-1])
                self.assertTrue(summary["display"] and summary["stopped_by_user"])
                self.assertEqual(summary["samples"], 1)
                rows = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(rows), 2 if skew > 10 else 1)
                show.assert_called_once_with(rows[0])
                self.assertEqual(rows[-1]["distraction"]["timestamp_ms"], skew)

    def test_summary_uses_each_clock_once_per_attempt_even_when_split(self):
        self.read.side_effect = [((9000, self.face), (9010, self.body)),
                                 ((9150, self.face), (9180, self.body)),
                                 ((9300, None), (9310, self.body)),
                                 ((9450, self.face), (9450, self.body))]
        self.assertEqual(self.cli(samples=4), 0)
        summary = json.loads(self.stderr.getvalue().splitlines()[-1])
        self.assertEqual(summary["samples"], 4)
        self.assertFalse(summary["display"] or summary["stopped_by_user"])
        self.assertEqual(summary["both_valid"], 2)
        self.assertEqual(summary["rows"], 5)
        self.assertEqual(summary["over_tolerance"], 1)
        self.assertEqual(summary["max_gap_ms"], 150)
        # Front intervals are all exactly 150 ms, including the failed attempt.
        front, side = summary["front"], summary["side"]
        self.assertEqual((front["readable"], front["max_interval_ms"], front["over_gap"]), (3, 150, 0))
        self.assertAlmostEqual(front["p95_interval_ms"], 150)
        # Side intervals are 170, 130 and 140 ms. Ignore the split row's placeholder.
        self.assertEqual((side["readable"], side["max_interval_ms"], side["over_gap"]), (4, 170, 1))
        self.assertAlmostEqual(side["p95_interval_ms"], 167)

    def test_summary_counts_late_failed_attempt_and_custom_gap_limit(self):
        self.read.side_effect = [((9000, self.face), (9001, self.body)),
                                 ((9101, self.face), (9121, None)),
                                 ((9201, self.face), (9205, self.body))]
        self.assertEqual(self.cli(max_gap_ms=100), 0)
        summary = json.loads(self.stderr.getvalue().splitlines()[-1])
        self.assertEqual(summary["over_tolerance"], 1)
        self.assertEqual(summary["rows"], 4)
        self.assertEqual(summary["max_gap_ms"], 100)
        self.assertEqual(summary["front"]["over_gap"], 1)
        self.assertEqual(summary["side"]["readable"], 2)
        self.assertEqual(summary["side"]["over_gap"], 1)
        self.assertEqual(summary["side"]["max_interval_ms"], 120)
        self.assertAlmostEqual(summary["side"]["p95_interval_ms"], 118.2)

    def test_single_attempt_has_no_intervals(self):
        self.assertEqual(self.cli(samples=1), 0)
        summary = json.loads(self.stderr.getvalue().splitlines()[-1])
        self.assertEqual(summary["samples"], 1)
        self.assertEqual(summary["over_tolerance"], 0)
        for view in ("front", "side"):
            self.assertEqual(summary[view]["readable"], 1)
            self.assertEqual(summary[view]["over_gap"], 0)
            self.assertIsNone(summary[view]["max_interval_ms"])
            self.assertIsNone(summary[view]["p95_interval_ms"])

    def test_rates_count_attempts_and_valid_pairs_instead_of_output_rows(self):
        self.read.side_effect = [((9000, self.face), (9001, self.body)),
                                 ((9100, self.face), (9111, self.body)),
                                 ((9200, None), (9201, self.body))]
        with patch.object(live, "perf_counter_ns", side_effect=[10_000_000, 510_000_000]):
            self.assertEqual(self.cli(), 0)
        summary = json.loads(self.stderr.getvalue().splitlines()[-1])
        self.assertEqual((summary["rows"], summary["elapsed_ms"]), (4, 500))
        self.assertEqual(summary["attempts_per_second"], 6)
        self.assertEqual(summary["valid_pairs_per_second"], 2)

    def test_relative_clocks_thresholds_and_html_handoff(self):
        self.assertEqual(self.cli(), 0)
        self.load.assert_called_once_with(self.fatigue, self.distraction)
        self.assertEqual(self.read.call_count, 3)
        self.assertTrue(self.closed)
        rows = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["timestamp_ms"] for r in rows], [0, 100, 200])
        self.assertEqual([r["distraction"]["timestamp_ms"] for r in rows], [10, 110, 210])
        self.assertEqual([r["closed_eye"]["state"] for r in rows], ["pending", "warning", "warning"])
        self.assertEqual([r["distraction"]["state"] for r in rows], ["pending", "pending", "warning"])
        page = self.output.with_suffix(".html")
        render(self.output, page)
        self.assertEqual(embedded(page), {"example": False, "rows": rows, "starts": [1, 2]})

    def test_unreadable_or_late_pairs_never_count_as_synchronized(self):
        self.read.side_effect = [((9000, None), (9005, self.body)),
                                 ((9100, self.face), (9105, None)),
                                 ((9200, self.face), (9211, self.body))]
        self.assertEqual(self.cli(), 1)
        self.assertTrue(self.closed)
        self.assertEqual(self.read.call_count, 3)

    def test_invalid_options_and_existing_output_do_not_open_cameras(self):
        for options in (dict(eye_ms=0), dict(distraction_ms=-1), dict(max_gap_ms=0),
                        dict(tolerance_ms=-1), dict(samples=0), dict(min_score=1.1)):
            with self.subTest(options=options), self.assertRaises(SystemExit) as error:
                self.cli(**options)
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(self.output.exists())
        self.output.write_bytes(b"existing")
        with self.assertRaises(SystemExit) as error:
            self.cli()
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(self.output.read_bytes(), b"existing")
        self.open.assert_not_called()

    def test_inference_failure_closes_pair_and_removes_partial_output(self):
        eyes, action = self.load.return_value

        def fail_second(frame, time):
            if time == 100:
                raise RuntimeError("synthetic inference failure")
            return eyes(frame, time)

        self.load.return_value = (fail_second, action)
        with self.assertRaises(SystemExit) as error:
            self.cli()
        self.assertEqual(error.exception.code, 2)
        self.assertTrue(self.closed)
        self.assertFalse(self.output.exists())
