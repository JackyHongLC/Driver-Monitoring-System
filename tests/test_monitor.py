"""Pair synthetic front and side recordings without opening a camera."""
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.fatigue.adapter import predict_frame as predict_face
from src.monitor import main, replay
from test_replay import Capture


class View(Capture):
    def __init__(self, times, offset, **options):
        super().__init__(times, **options)
        self.offset = offset

    def retrieve(self):
        ok, frame = super().retrieve()
        frame.fill(self.offset + self.index)
        return ok, frame


def observe(frame_bgr, timestamp_ms):
    pixel = None if frame_bgr is None else int(frame_bgr[0, 0, 0])
    return {"timestamp_ms": timestamp_ms, "valid": frame_bgr is not None, "pixel": pixel}


class MonitorReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.front = Path(tmp.name) / "front.avi"
        self.side = Path(tmp.name) / "side.avi"
        self.front.touch()
        self.side.touch()
        self.output = Path(tmp.name) / "monitor.jsonl"

    def run_views(self, front, side, fatigue=observe, **options):
        with patch.object(cv2, "VideoCapture", side_effect=[front, side]) as open_video:
            replay(self.front, self.side, self.output, observe, fatigue, tolerance_ms=10, **options)
        self.assertEqual([Path(call.args[0]) for call in open_video.call_args_list], [self.front, self.side])
        self.assertTrue(front.closed and side.closed)
        return [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]

    def test_signed_boundary_outside_tolerance_and_unmatched_tail(self):
        front = View([0, 100, 210, 300], 10)
        side = View([10, 90, 221, 300, 400], 50)
        rows = self.run_views(front, side)
        self.assertEqual([r["timestamp_ms"] for r in rows], [0, 90, 210, 221, 300, 400])
        self.assertEqual([r["skew_ms"] for r in rows], [10, -10, None, None, 0, None])
        self.assertEqual([r.get("unpaired_view") for r in rows], [None, None, "front", "side", None, "side"])
        self.assertEqual([r["fatigue"]["pixel"] for r in rows], [10, 11, 12, None, 13, None])
        self.assertEqual([r["distraction"]["pixel"] for r in rows], [50, 51, None, 52, 53, 54])
        self.assertEqual([r["fatigue"]["timestamp_ms"] for r in rows], [0, 100, 210, 221, 300, 400])
        self.assertEqual([r["distraction"]["timestamp_ms"] for r in rows], [10, 90, 210, 221, 300, 400])

    def test_failed_retrieval_keeps_other_view_and_both_source_times(self):
        rows = self.run_views(View([0, 100, 200], 10, missing={1}), View([5, 105, 205], 50))
        self.assertEqual(rows[1]["skew_ms"], 5)
        self.assertEqual(rows[1]["fatigue"], observe(None, 100))
        self.assertEqual(rows[1]["distraction"], {"timestamp_ms": 105, "valid": True, "pixel": 51})
        self.assertEqual(rows[2]["fatigue"]["pixel"], 12)

    def test_each_view_uses_its_own_fixed_rate(self):
        rows = self.run_views(View([0, 0, 0], 10), View([0, 0], 50), front_fps=10, side_fps=5)
        self.assertEqual([r["timestamp_ms"] for r in rows], [0, 100, 200])
        self.assertEqual([r["distraction"]["pixel"] for r in rows], [50, None, 51])

    def test_model_error_removes_incomplete_output_and_releases_video(self):
        def fail_second(frame_bgr, timestamp_ms):
            if timestamp_ms == 100:
                raise RuntimeError("synthetic failure")
            return observe(frame_bgr, timestamp_ms)

        front, side = View([0, 100], 10), View([0, 100], 50)
        with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
            self.run_views(front, side, fatigue=fail_second)
        self.assertTrue(front.closed and side.closed)
        self.assertFalse(self.output.exists())

    def test_existing_output_is_untouched(self):
        self.output.write_bytes(b"previous run")
        with self.assertRaises(FileExistsError):
            self.run_views(View([0], 10), View([0], 50))
        self.assertEqual(self.output.read_bytes(), b"previous run")

    def test_one_recording_cannot_substitute_for_two_views(self):
        with self.assertRaises(ValueError):
            replay(self.front, self.front, self.output, observe, observe, tolerance_ms=5)
        self.assertFalse(self.output.exists())

    def check_sync(self, front, side, *extra):
        args = ["monitor", "--front", str(self.front), "--side", str(self.side),
                "--check-sync", "--tolerance-ms", "10", *extra]
        out = io.StringIO()
        with patch("sys.argv", args), patch.object(cv2, "VideoCapture", side_effect=[front, side]), \
                patch.dict("sys.modules", {"ultralytics": None, "torch": None}), redirect_stdout(out):
            code = main()
        self.assertTrue(front.closed and side.closed)
        self.assertFalse(self.output.exists())
        return code, json.loads(out.getvalue())

    def test_check_sync_measures_valid_frames_on_each_clock(self):
        code, data = self.check_sync(View([0, 100, 200, 300], 10, missing={2}),
                                     View([0, 110, 195], 50), "--side-offset-ms", "100")
        self.assertEqual(code, 0)
        self.assertEqual((data["paired"], data["both_valid"], data["front_only"]), (3, 2, 1))
        self.assertEqual(data["max_abs_skew_ms"], 5)
        self.assertEqual((data["front_max_gap_ms"], data["side_max_gap_ms"]), (200, 110))

    def test_no_overlap_has_no_skew_measurement(self):
        code, data = self.check_sync(View([0], 10), View([500], 50))
        self.assertEqual(code, 1)
        for key in ("max_abs_skew_ms", "front_max_gap_ms", "side_max_gap_ms"):
            self.assertIsNone(data[key])

    def test_check_sync_rejects_output(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            self.check_sync(None, None, "--output", str(self.output))
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.output.exists())

    def test_negative_side_offset(self):
        rows = self.run_views(View([0, 100], 10), View([0, 100, 200], 50), side_offset_ms=-100)
        self.assertEqual([r["skew_ms"] for r in rows], [None, 0, 0])
        self.assertEqual([r["fatigue"]["pixel"] for r in rows], [None, 10, 11])

    def test_two_real_decoders_with_synthetic_recordings(self):
        for path, intensity in ((self.front, 25), (self.side, 220)):
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
            try:
                self.assertTrue(writer.isOpened())
                for _ in range(3):
                    writer.write(np.full((48, 64, 3), intensity, dtype=np.uint8))
            finally:
                writer.release()

        def predict(frame, **kwargs):
            self.assertLess(frame.mean(), 40)
            boxes = SimpleNamespace(cls=np.array([1]), conf=np.array([.9]), xyxy=np.array([[1, 2, 5, 7]]))
            return [SimpleNamespace(names=["closed_eye", "open_eye", "yawning"], boxes=boxes)]

        front_model = partial(predict_face, SimpleNamespace(predict=predict))
        summary = replay(self.front, self.side, self.output, observe, front_model,
                         tolerance_ms=5, side_offset_ms=100)
        self.assertEqual((summary["paired"], summary["both_valid"]), (2, 2))
        self.assertEqual(summary["max_abs_skew_ms"], 0)
        self.assertEqual(summary, replay(self.front, self.side, tolerance_ms=5, side_offset_ms=100))
        rows = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["timestamp_ms"] for r in rows], [0, 100, 200, 300])
        self.assertFalse(rows[0]["distraction"]["valid"])
        self.assertGreater(rows[1]["distraction"]["pixel"], 200)
        self.assertEqual(rows[1]["fatigue"]["detections"][0]["label"], "open_eye")
        self.assertIsNone(rows[-1]["fatigue"]["detections"])
