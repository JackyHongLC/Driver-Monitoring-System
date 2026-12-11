import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from src.distraction.__main__ import export_onnx
from src.distraction.model import PROFILES, build_model, load_model
from src.distraction.demo import observations, prepare
from src.distraction.replay import main, replay


class Capture:
    """Expose explicit media times and failed retrievals without relying on codec behavior."""
    def __init__(self, times, missing=(), count=None):
        self.times = times
        self.missing = missing
        self.count = len(times) if count is None else count
        self.index = -1
        self.closed = False

    def isOpened(self):
        return not self.closed

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return self.count
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self.times[self.index]
        raise AssertionError(prop)

    def grab(self):
        self.index += 1
        return self.index < len(self.times)

    def retrieve(self):
        # A failed decoder may still leave a stale buffer.
        return self.index not in self.missing, np.zeros((24, 32, 3), dtype=np.uint8)

    def release(self):
        self.closed = True


class ReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.video = Path(tmp.name) / "clip.avi"
        self.output = Path(tmp.name) / "結果" / "observations.jsonl"
        self.model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                         torch.nn.Linear(3, 10)).eval()

    def rows(self):
        return [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]

    def run_capture(self, capture, **options):
        self.video.touch()
        with patch("src.distraction.replay.cv2.VideoCapture", return_value=capture):
            return replay(self.model, self.video, self.output, **options)

    def test_missing_gap_and_recovery(self):
        capture = Capture([0, 100, 220, 710], missing={1})
        summary = self.run_capture(capture, max_gap_ms=120)
        self.assertTrue(capture.closed)
        self.assertEqual(summary["invalid_frames"], 1)
        self.assertEqual(summary["gap_markers"], 1)
        rows = self.rows()
        self.assertEqual([r["timestamp_ms"] for r in rows], [0, 100, 220, 340, 710])
        self.assertEqual([r["valid"] for r in rows], [True, False, True, False, True])
        for row in (rows[1], rows[3]):
            for field in ("class_id", "label", "confidence", "probabilities"):
                self.assertIsNone(row[field])

    def test_bad_timing_or_incomplete_video_leaves_no_output(self):
        for capture in (Capture([]), Capture([0], missing={0}), Capture([0, 0]),
                        Capture([50, 40]), Capture([float("nan")]), Capture([0], count=2)):
            with self.assertRaises(ValueError):
                self.run_capture(capture)
            self.assertTrue(capture.closed)
            self.assertFalse(self.output.exists())

    def test_explicit_fixed_fps_and_no_overwrite(self):
        summary = self.run_capture(Capture([0, 0, 0]), fps=30)
        self.assertEqual(summary["time_source"], "fixed_fps")
        self.assertEqual([r["timestamp_ms"] for r in self.rows()], [0, 33, 67])
        original = self.output.read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_capture(Capture([0]))
        self.assertEqual(self.output.read_bytes(), original)
        for options in ({"fps": 0}, {"fps": float("nan")}, {"max_gap_ms": -1}):
            with self.assertRaises(ValueError):
                self.run_capture(Capture([0]), **options)

    def test_cli_decodes_real_synthetic_recording(self):
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        try:
            self.assertTrue(writer.isOpened())
            for value in (0, 127, 255):
                writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
        finally:
            writer.release()
        model = build_model()
        with torch.no_grad():
            model.classifier[-1].bias[1] = 4
        checkpoint = self.video.with_suffix(".pt")
        codes, labels = PROFILES["sam_dd"]
        torch.save(dict(profile="sam_dd", codes=codes, labels=labels,
                        state_dict=model.state_dict()), checkpoint)
        args = ["replay", str(checkpoint), str(self.video), "--output", str(self.output)]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()) as log:
            main()
        summary = json.loads(log.getvalue())
        self.assertEqual(summary["valid_frames"], 3)
        self.assertEqual(summary["time_source"], "video_ms")
        rows = self.rows()
        self.assertEqual([r["timestamp_ms"] for r in rows], [0, 100, 200])
        self.assertEqual([r["class_id"] for r in rows], ["sam1"] * 3)
        self.assertEqual(rows[0]["label"], "喝水")
        self.assertEqual(tuple(rows[0]["probabilities"]), codes)
        demo = prepare(observations(self.output), example=False)
        self.assertEqual(demo["profile"], "sam_dd")
        self.assertEqual(demo["labels"][1], "喝水")
        self.assertEqual(demo["frames"][0][1][1], rows[0]["confidence"])
        mixed = [next(observations(None)), rows[1]]
        with self.assertRaisesRegex(ValueError, "類別表"):
            prepare(mixed, example=False)

        # Run the exported classifier on the very same decoded video, without the checkpoint.
        exported = checkpoint.with_suffix(".onnx")
        export_onnx(load_model(checkpoint), torch.zeros(1, 3, 224, 224), exported)
        result = self.output.with_name("onnx.jsonl")
        args = ["replay", str(exported), str(self.video), "--output", str(result)]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()) as log, patch("torch.load") as load:
            main()
        load.assert_not_called()
        self.assertEqual(json.loads(log.getvalue()), summary)
        for actual, expected in zip(observations(result), rows, strict=True):
            for key in ("timestamp_ms", "valid", "class_id", "label"):
                self.assertEqual(actual[key], expected[key])
            self.assertEqual(tuple(actual["probabilities"]), codes)
            np.testing.assert_allclose(list(actual["probabilities"].values()),
                                       list(expected["probabilities"].values()), rtol=1e-5, atol=1e-6)
