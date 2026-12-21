"""Exercise the live warning CLI with synthetic frames and no camera or model access."""
from contextlib import contextmanager, ExitStack, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

import numpy as np

from src import live
from src.distraction.demo import observations
from src.ui.warnings import render, render_monitor
from src.warning.replay import preview
from src.warning.yawns import analyze
from test_warning_ui import embedded


THRESHOLDS = dict(eye_ms=100, distraction_ms=200, max_gap_ms=150, min_score=.7)
DISTRACTED = dict(class_id="c1", label="右手傳訊息", confidence=.82)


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
        self.monitor = root / "觀測.jsonl"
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
        # Keep the decision clock in the same synthetic epoch as the grab times.
        stack.enter_context(patch.object(live, "monotonic_ns", return_value=10_000_000_000))
        self.read.side_effect = [((t, self.face), (t + 10, self.body)) for t in (9000, 9100, 9200)]

    def cli(self, display=False, bell=False, terminal=False, **options):
        args = dict(front=0, side=1, samples=3, tolerance_ms=10, fatigue=self.fatigue,
                    distraction=self.distraction, output=self.output, **THRESHOLDS)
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
                for view in ("front", "side"):
                    self.assertEqual(summary[view]["grab_to_decision_ms"]["samples"], 1)
                rows = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(rows), 2 if skew > 10 else 1)
                show.assert_called_once_with(rows[0], action=DISTRACTED if skew <= 10 else None)
                self.assertEqual(rows[-1]["distraction"]["timestamp_ms"], skew)

    def test_display_uses_current_action_even_below_threshold_and_clears_missing_views(self):
        self.read.side_effect = [((9000, self.face), (9010, self.body)),
                                 ((9100, self.face), (9111, self.body)),
                                 ((9200, self.face), (9210, None))]
        normal = next(iter(observations(None)))
        eyes, action = self.load.return_value

        def classify(frame, time):
            return dict(normal, timestamp_ms=time) if time == 111 else action(frame, time)

        self.load.return_value = (eyes, classify)
        with patch.object(live, "window") as window:
            show = window.return_value.__enter__.return_value
            show.return_value = True
            self.assertEqual(self.cli(display=True, min_score=.9, monitor_output=self.monitor), 0)
        self.assertEqual(self.read.call_count, 3)
        rows = list(observations(self.output))
        self.assertEqual(rows, list(preview(observations(self.monitor), **(THRESHOLDS | dict(min_score=.9)))))
        self.assertEqual(self.output.read_text(encoding="utf-8"), self.stdout.getvalue())
        self.assertEqual(rows[0]["distraction"]["state"], "unknown")
        self.assertEqual(show.call_args_list, [
            call(rows[0], action=DISTRACTED),
            call(rows[1], action=None),
            call(rows[2], action=dict(class_id="c0", label="正常駕駛", confidence=.91)),
            call(rows[3], action=None),
        ])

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

    def test_decision_latency_uses_each_readable_grab_and_its_own_warning_row(self):
        self.read.side_effect = [((9000, self.face), (9010, self.body)),
                                 ((9100, self.face), (9120, self.body)),
                                 ((9200, None), (9208, self.body)),
                                 ((9300, self.face), (9305, None))]
        decisions = [t * 1_000_000 + 999_999 for t in (9025, 9145, 9155, 9233, 9330)]
        with patch.object(live, "monotonic_ns", side_effect=decisions) as clock:
            self.assertEqual(self.cli(samples=4), 0)
        self.assertEqual(clock.call_count, 5)
        summary = json.loads(self.stderr.getvalue().splitlines()[-1])
        # Front delays are 25, 45, 30 ms. Side delays are 15, 35, 25 ms.
        for view, median, p95, maximum in (("front", 30, 43.5, 45), ("side", 25, 34, 35)):
            latency = summary[view]["grab_to_decision_ms"]
            self.assertEqual((latency["samples"], latency["p50"], latency["max"]), (3, median, maximum))
            self.assertAlmostEqual(latency["p95"], p95)

    def test_decision_latency_counts_low_confidence_but_not_missing_images(self):
        self.read.side_effect = [((9000, None), (9010, self.body))]
        with patch.object(live, "monotonic_ns", return_value=9022_000_000):
            self.assertEqual(self.cli(samples=1, min_score=.99), 1)
        self.assertEqual(json.loads(self.stdout.getvalue())["distraction"]["state"], "unknown")
        summary = json.loads(self.stderr.getvalue().splitlines()[-1])
        self.assertEqual(summary["front"]["grab_to_decision_ms"], dict(samples=0, p50=None, p95=None, max=None))
        self.assertEqual(summary["side"]["grab_to_decision_ms"], dict(samples=1, p50=12, p95=12, max=12))

    def test_decision_before_side_grab_removes_both_partial_logs(self):
        with patch.object(live, "monotonic_ns", side_effect=[9020_000_000, 9109_000_000]):
            with self.assertRaises(SystemExit) as error:
                self.cli(samples=2, monitor_output=self.monitor)
        self.assertEqual(error.exception.code, 2)
        self.assertTrue(self.closed)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.monitor.exists())

    def test_split_row_rejects_decision_clock_rollback(self):
        self.read.side_effect = [((9000, self.face), (9020, self.body))]
        with patch.object(live, "monotonic_ns", side_effect=[9050_000_000, 9049_000_000]):
            with self.assertRaises(SystemExit) as error:
                self.cli(samples=1)
        self.assertEqual(error.exception.code, 2)
        self.assertTrue(self.closed)
        self.assertFalse(self.output.exists())

    def test_equal_millisecond_is_a_valid_zero_delay(self):
        with patch.object(live, "monotonic_ns", return_value=9010_000_000):
            self.assertEqual(self.cli(samples=1), 0)
        summary = json.loads(self.stderr.getvalue())
        self.assertEqual(summary["front"]["grab_to_decision_ms"]["p95"], 10)
        self.assertEqual(summary["side"]["grab_to_decision_ms"], dict(samples=1, p50=0, p95=0, max=0))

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
        self.assertEqual(list(self.output.parent.glob("*.jsonl")), [self.output])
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
        self.assertEqual(embedded(page), {
            "example": False, "rows": rows, "starts": [1, 2],
            "start_channels": [["closed_eye"], ["distraction"]],
            "warning_counts": {"closed_eye": 1, "distraction": 1},
        })

    def test_live_yawns_match_replay_across_split_and_missing_frames(self):
        limits = dict(min_yawn_ms=100, separation_ms=100, window_ms=1000, min_count=1)
        eyes, action = self.load.return_value

        def yawning(frame, time):
            face = eyes(frame, time)
            if frame is not None:
                face["detections"].append(dict(label="yawning", confidence=.95))
            return face

        self.load.return_value = (yawning, action)
        self.read.side_effect = [((9000, self.face), (9010, self.body)),
                                 ((9100, self.face), (9111, self.body)),
                                 ((9200, None), (9210, self.body))]
        with patch.object(live, "window") as window:
            show = window.return_value.__enter__.return_value
            show.return_value = True
            self.assertEqual(self.cli(display=True, monitor_output=self.monitor, **limits), 0)
        self.assertEqual(self.read.call_count, 3)
        self.assertEqual(json.loads(self.stderr.getvalue())["yawn_thresholds"], limits)
        page = self.monitor.with_suffix(".html")
        render_monitor(self.monitor, page, **THRESHOLDS, yawn_thresholds=limits)
        data = embedded(page)
        events = [c.kwargs["yawn"] for c in show.call_args_list]
        self.assertEqual(events, data["yawns"])
        self.assertEqual([e and e["state"] for e in events], ["pending", "counted", None, "unknown"])
        self.assertEqual(events[-1]["count"], 1)
        self.assertEqual(data["rows"], list(observations(self.output)))

    def test_yawn_flags_require_display_and_all_positive_values_before_capture(self):
        limits = dict(min_yawn_ms=100, separation_ms=100, window_ms=1000, min_count=1)
        for options in (limits, dict(display=True, min_count=1), dict(limits, display=True, window_ms=0)):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self.cli(**options)
        self.load.assert_not_called()
        self.open.assert_not_called()

    def test_monitor_round_trip_to_warnings_actions_and_yawns(self):
        eyes, action = self.load.return_value

        def yawning(frame, time):
            face = eyes(frame, time)
            face["detections"].append(dict(label="yawning", confidence=.95, xyxy=[0, 1, 4, 5]))
            return face

        self.load.return_value = (yawning, action)
        self.assertEqual(self.cli(monitor_output=self.monitor), 0)
        self.assertEqual(self.read.call_count, 3)
        self.assertEqual(self.output.read_text(encoding="utf-8"), self.stdout.getvalue())
        page = self.monitor.with_suffix(".html")
        thresholds = json.loads(self.stderr.getvalue())["monitor_thresholds"]
        self.assertEqual(thresholds, THRESHOLDS)
        render_monitor(self.monitor, page, **thresholds)
        data = embedded(page)
        self.assertEqual(data["rows"], list(observations(self.output)))
        self.assertEqual([a["class_id"] for a in data["actions"]], ["c1"] * 3)
        yawns = analyze(observations(self.monitor), min_yawn_ms=100, separation_ms=100,
                        max_gap_ms=150, window_ms=1000, min_count=2, min_score=.7)
        self.assertEqual([(r["timestamp_ms"], r["count"]) for r in yawns], [(0, 0), (100, 1), (200, 1)])

    def test_monitor_keeps_both_split_rows_on_display_stop_after_failed_read(self):
        self.read.side_effect = [((9000, None), (9011, self.body))]
        with patch.object(live, "window") as window:
            window.return_value.__enter__.return_value.return_value = False
            self.assertEqual(self.cli(display=True, monitor_output=self.monitor), 1)
        self.read.assert_called_once()
        front, side = observations(self.monitor)
        self.assertEqual((front["unpaired_view"], side["unpaired_view"]), ("front", "side"))
        self.assertFalse(front["fatigue"]["valid"])
        self.assertTrue(side["distraction"]["valid"])
        warnings = list(observations(self.output))
        self.assertEqual([r["timestamp_ms"] for r in warnings], [0, 11])
        self.assertEqual(warnings, list(preview([front, side], **THRESHOLDS)))

    def test_monitor_paths_must_be_distinct_and_new_before_opening_cameras(self):
        with self.assertRaises(SystemExit) as error:
            self.cli(monitor_output=self.output)
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.output.exists())
        for existing, other in ((self.monitor, self.output), (self.output, self.monitor)):
            with self.subTest(existing=existing):
                existing.write_bytes(b"existing")
                with self.assertRaises(SystemExit) as error:
                    self.cli(monitor_output=self.monitor)
                self.assertEqual(error.exception.code, 2)
                self.assertEqual(existing.read_bytes(), b"existing")
                self.assertFalse(other.exists())
                existing.unlink()
        self.open.assert_not_called()

    def test_unwritable_monitor_destination_rolls_back_only_new_warning_file(self):
        self.monitor.write_bytes(b"existing file instead of a directory")
        with self.assertRaises(SystemExit) as error:
            self.cli(monitor_output=self.monitor / "trial.jsonl")
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.monitor.read_bytes(), b"existing file instead of a directory")
        self.open.assert_not_called()

    def test_monitor_and_warning_partials_removed_on_failure_or_interrupt(self):
        for failure, expected in ((RuntimeError(), SystemExit), (KeyboardInterrupt(), KeyboardInterrupt)):
            with self.subTest(failure=failure):
                self.closed = False
                self.read.side_effect = [((9000, self.face), (9010, self.body)), failure]
                with self.assertRaises(expected):
                    self.cli(monitor_output=self.monitor)
                self.assertTrue(self.closed)
                self.assertFalse(self.output.exists())
                self.assertFalse(self.monitor.exists())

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
