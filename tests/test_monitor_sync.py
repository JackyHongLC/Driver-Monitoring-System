"""Two-point recording alignment with synthetic media clocks and frame IDs."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.distraction.demo import observations
from src.monitor import RecordingClock, main, replay
from src.warning.replay import preview
from test_monitor import View, observe


class MonitorSyncTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.front = Path(tmp.name) / "front.avi"
        self.side = Path(tmp.name) / "side.avi"
        self.output = Path(tmp.name) / "monitor.jsonl"
        self.front.touch()
        self.side.touch()

    def infer(self, views, points):
        with patch("cv2.VideoCapture", side_effect=views):
            summary = replay(self.front, self.side, self.output, observe, observe,
                             tolerance_ms=1, sync_points_ms=points)
        rows = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        return summary, rows

    def test_positive_offset_drift_rounding_and_missing_frames_match_cli_preflight(self):
        # Side times map to 20 + 201/200 * t. Half ties at 120.5 and 321.5 round to even.
        points = (20, 0, 422, 400)

        def views():
            return [View([0, 20, 120, 221, 322, 422], 10, missing={2}),
                    View([0, 100, 200, 300, 350, 400], 50, missing={2})]

        args = ["monitor", "--front", str(self.front), "--side", str(self.side), "--check-sync",
                "--tolerance-ms", "1", "--sync-points-ms", *map(str, points)]
        out = io.StringIO()
        with patch("sys.argv", args), patch("cv2.VideoCapture", side_effect=views()), redirect_stdout(out):
            self.assertEqual(main(), 0)
        summary, rows = self.infer(views(), points)
        self.assertEqual(summary, json.loads(out.getvalue()))
        self.assertEqual(summary["sync_points_ms"], list(points))
        self.assertEqual(summary["side_offset_ms"], 20)
        self.assertEqual((summary["paired"], summary["both_valid"]), (5, 3))
        self.assertEqual([r["timestamp_ms"] for r in rows], [0, 20, 120, 221, 322, 372, 422])
        self.assertEqual([r["skew_ms"] for r in rows], [None, 0, 0, 0, 0, None, 0])
        self.assertEqual([r["fatigue"]["pixel"] for r in rows], [10, 11, None, 13, 14, None, 15])
        self.assertEqual([r["distraction"]["pixel"] for r in rows], [None, 50, 51, None, 53, 54, 55])

    def test_negative_side_origin_shifts_both_clocks_and_preserves_signed_skew(self):
        views = [View([0, 98, 197, 296], 10), View([0, 100, 200, 300, 400], 50)]
        summary, rows = self.infer(views, (98, 200, 296, 400))
        self.assertEqual(summary["side_offset_ms"], -100)
        self.assertEqual(rows[0]["unpaired_view"], "side")
        self.assertEqual([r["distraction"]["timestamp_ms"] for r in rows], [0, 99, 198, 297, 396])
        self.assertEqual([r["fatigue"]["timestamp_ms"] for r in rows[1:]], [100, 198, 297, 396])
        self.assertEqual([r["skew_ms"] for r in rows], [None, -1, 0, 0, 0])

    def test_cli_rejects_manual_offset_even_zero_with_sync_points(self):
        args = ["monitor", "--front", str(self.front), "--side", str(self.side), "--check-sync",
                "--tolerance-ms", "1", "--side-offset-ms", "0", "--sync-points-ms", "20", "0", "221", "200"]
        with patch("sys.argv", args), patch("cv2.VideoCapture") as capture, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                main()
        self.assertEqual(error.exception.code, 2)
        capture.assert_not_called()

    def test_invalid_events_rejected_before_decoding(self):
        with patch("cv2.VideoCapture") as capture:
            for points in ((0, 0, 1), (-1, 0, 2, 3), (0, False, 1, 1),
                           (1, 0, 1, 2), (0, 2, 3, 1), (0, 1, 2, 1.5)):
                with self.subTest(points=points), self.assertRaises(ValueError):
                    replay(self.front, self.side, tolerance_ms=1, sync_points_ms=points)
            capture.assert_not_called()

    def test_outside_media_or_collapsed_time_removes_incomplete_output(self):
        for front, side, points, reason in (
            ([5, 100], [0, 100], (0, 0, 100, 100), "正面第一個"),
            ([0, 100], [0, 90], (0, 0, 100, 100), "側面錄影未涵蓋"),
            ([0, 20], [0, 1, 100], (0, 0, 20, 100), "側面校時後"),
        ):
            views = [View(front, 10), View(side, 50)]
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, reason):
                    self.infer(views, points)
                self.assertTrue(all(view.closed for view in views))
                self.assertFalse(self.output.exists())

    def test_annotation_mapping_keeps_fractional_origin_until_final_rounding(self):
        clock = RecordingClock(sync_points_ms=(1200, 1000, 61300, 61000))
        self.assertEqual(clock.side_offset_ms, 198)
        self.assertEqual([clock.side_ms(t) for t in (1000, 31000, 61000)], [1200, 31250, 61300])
        self.assertEqual(clock.side_ms(200), 399)
        for t in (-1, False, 0.5):
            with self.assertRaises(ValueError):
                clock.side_ms(t)

    def test_synthetic_mjpeg_drift_through_both_warning_timers(self):
        # Matching frame numbers represent the same instant on two different media clocks.
        for path, color, fps in ((self.front, 30, 25), (self.side, 205, 24.875)):
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
            try:
                self.assertTrue(writer.isOpened())
                for index in range(101):
                    frame = np.full((48, 64, 3), color, np.uint8)
                    frame[:12, :14] = index
                    writer.write(frame)
            finally:
                writer.release()

        _, distracted, _ = observations(None)

        def eyes(frame, time):
            self.assertLess(frame.mean(), 60)
            return dict(timestamp_ms=time, valid=True, detections=[dict(label="closed_eye", confidence=.95)])

        def action(frame, time):
            self.assertGreater(frame.mean(), 170)
            return dict(distracted, timestamp_ms=time)

        options = dict(tolerance_ms=1, front_fps=25, side_fps=24.875)
        self.assertEqual(replay(self.front, self.side, **options)["both_valid"], 8)
        summary = replay(self.front, self.side, self.output, action, eyes,
                         sync_points_ms=(0, 0, 4000, 4020), **options)
        self.assertEqual((summary["both_valid"], summary["max_abs_skew_ms"]), (101, 0))
        warnings = list(preview(observations(self.output), eye_ms=2000, distraction_ms=2000,
                                max_gap_ms=45, min_score=.7))
        for channel in ("closed_eye", "distraction"):
            first = next(row[channel] for row in warnings if row[channel]["state"] == "warning")
            self.assertEqual(first["timestamp_ms"], 2000)
