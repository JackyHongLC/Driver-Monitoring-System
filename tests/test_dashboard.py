import base64
import unittest

import cv2
import numpy as np

from src.dashboard import Dashboard, decode, parse_options
from src.distraction.deployment import PROFILES
from src.live import DriveSession


def observation(ms, eye="closed_eye", action=5, yawn=False):
    codes, labels = PROFILES["sam_dd"]
    boxes = [dict(label=eye, confidence=.9)] if eye else []
    if yawn:
        boxes.append(dict(label="yawning", confidence=.9))
    return dict(timestamp_ms=ms, skew_ms=0,
                fatigue=dict(timestamp_ms=ms, valid=True, detections=boxes),
                distraction=dict(timestamp_ms=ms, valid=True, class_id=codes[action],
                                 label=labels[action], confidence=1.,
                                 probabilities={k: float(i == action) for i, k in enumerate(codes)}))


class TestDashboard(unittest.TestCase):
    def test_pose_defaults_and_explicit_classifier(self):
        args = parse_options([])
        self.assertEqual(args.distraction_backend, "yolo-pose")
        self.assertEqual((args.fatigue.name, args.pose_det.name, args.pose_model.name),
                         ("best.pt", "yolo11n.pt", "yolo11n-pose.pt"))
        self.assertEqual((args.min_score, args.max_gap_ms, args.min_yawn_ms, args.separation_ms,
                          args.yawn_count), (.38, 600, 350, 300, 1))
        old = parse_options(["--distraction", "model.engine"])
        self.assertEqual((old.distraction_backend, old.min_score, old.yawn_count), ("classifier", .7, 2))
        self.assertEqual(parse_options(["--min-score", ".6"]).min_score, .6)

    def test_single_yawn_clears_when_mouth_evidence_ends(self):
        session = DriveSession(min_count=1, min_yawn_ms=350, max_gap_ms=600)
        for ms in (0, 200, 350, 500):
            state = session.update(observation(ms, "open_eye", 0, True))
            self.assertEqual(state["alerts"], ["yawn"] if ms >= 350 else [])
        self.assertFalse(session.update(observation(600, "open_eye", 0))["alerts"])

    def test_independent_timers(self):
        session = DriveSession()
        for ms in range(0, 2100, 100):
            state = session.update(observation(ms))
            expected = ["eyes"] if ms >= 1000 else []
            if ms >= 2000:
                expected.append("phone")
            self.assertEqual(state["alerts"], expected)
        self.assertEqual(state["behavior"], "右手傳訊息")
        self.assertEqual(session.update(observation(2100, "open_eye", 9))["alerts"], ["distraction"])
        self.assertEqual(session.update(observation(2200, "open_eye", 0))["alerts"], [])

    def test_yawn_separation_and_gap(self):
        session = DriveSession()
        for ms in range(0, 1800, 100):
            state = session.update(observation(ms, "open_eye", 0, ms < 600 or ms >= 1200))
        self.assertEqual(state["alerts"], ["yawn"])
        self.assertEqual(session.update(observation(1900, None, 0))["mouth"], "無法判讀")
        self.assertEqual(session.update(observation(33000))["alerts"], [])

    def test_uncertain_and_missing(self):
        session = DriveSession()
        row = observation(0, None)
        row["distraction"]["confidence"] = .55
        row["distraction"]["probabilities"].update(sam5=.55, sam0=.45)
        state = session.update(row)
        self.assertEqual(state["eye"], "無法判讀")
        self.assertEqual(state["behavior"], "無法判讀")
        self.assertEqual(state["alerts"], [])

    def test_browser_sessions_and_missing_view(self):
        def face(frame, ms):
            if frame is None:
                return dict(timestamp_ms=ms, valid=False, detections=None)
            return observation(ms)["fatigue"]

        def side(frame, ms):
            if frame is None:
                return dict(timestamp_ms=ms, valid=False, class_id=None, label=None,
                            probabilities=None, confidence=None)
            return observation(ms)["distraction"]

        app = Dashboard(face, side)
        jpeg = base64.b64encode(cv2.imencode(".jpg", np.arange(192, dtype=np.uint8).reshape(8, 8, 3))[1]).decode()
        for ms in range(0, 1100, 100):
            result = app.process(dict(session="one", front=dict(ms=ms, jpeg=jpeg)))
        self.assertEqual(result["alerts"], ["eyes"])
        self.assertEqual(result["behavior"], "未啟用")
        self.assertFalse(app.process(dict(session="two", front=dict(ms=0, jpeg=jpeg)))["alerts"])
        self.assertFalse(app.process(dict(session="one", front=dict(ms=1100, jpeg=None)))["alerts"])
        result = app.process(dict(session="two", side=dict(ms=0, jpeg=jpeg)))
        self.assertEqual(result["eye"], "未啟用")
        self.assertEqual(result["behavior"], "右手傳訊息")

    def test_uniform_camera_image_is_unreadable(self):
        blank = np.zeros((20, 20, 3), np.uint8)
        jpeg = base64.b64encode(cv2.imencode(".jpg", blank)[1]).decode()
        self.assertEqual(decode(dict(ms=12, jpeg=jpeg)), (12, None))

    def test_invalid_image(self):
        for sample in (None, {}, dict(ms=False, jpeg=None), dict(ms=1, jpeg="YWJj"),
                       dict(ms=1, jpeg="!")):
            with self.assertRaises(ValueError):
                decode(sample)
