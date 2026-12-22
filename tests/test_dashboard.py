import base64
from threading import Barrier, current_thread
import unittest

import cv2
import numpy as np

from src.dashboard import Dashboard, decode, parse_options
from src.distraction.deployment import PROFILES
from src.live import DriveSession
from src.fatigue.adapter import with_mouth_zoom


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
    def test_dual_predictions_reuse_worker_and_keep_diagnostics(self):
        workers = []
        def predictor(key):
            def run(frame, ms):
                workers.append(current_thread())
                return observation(ms, action=2)[key]
            return run

        app = Dashboard(predictor("fatigue"), predictor("distraction"))
        self.addCleanup(app._worker.shutdown)
        image = np.arange(192, dtype=np.uint8).reshape(8, 8, 3)
        jpeg = base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()
        for ms in (0, 100):
            sample = dict(ms=ms, jpeg=jpeg)
            result = app.process(dict(session="both", front=sample, side=sample))
            self.assertEqual(result["behavior"], "講電話")
            self.assertEqual(result["progress"]["distraction_ms"], ms)
            self.assertEqual(set(result["checks"]), {"front", "side"})
        self.assertEqual(len(workers), 4)
        self.assertEqual(len(set(workers)), 1)
        self.assertIsNot(workers[0], current_thread())

    def test_parallel_pairs_join_before_advancing_timers(self):
        gate = Barrier(2, timeout=3)
        workers = {}
        def predictor(key):
            def run(frame, ms):
                workers.setdefault(key, set()).add(current_thread())
                gate.wait()
                return observation(ms, action=2)[key]
            return run

        app = Dashboard(predictor('fatigue'), predictor('distraction'), parallel=True)
        self.addCleanup(app._worker.shutdown)
        self.addCleanup(app._side.shutdown)
        image = np.arange(192, dtype=np.uint8).reshape(8, 8, 3)
        jpeg = base64.b64encode(cv2.imencode('.jpg', image)[1]).decode()
        for ms in (0, 100, 200):
            sample = dict(ms=ms, jpeg=jpeg)
            result = app.process(dict(session='pair', front=sample, side=sample))
            self.assertEqual(result['progress']['distraction_ms'], ms)
            self.assertEqual(result['progress']['eye_ms'], ms)
            self.assertTrue(all(c['valid'] for c in result['checks'].values()))
        self.assertEqual([len(w) for w in workers.values()], [1, 1])
        self.assertTrue(workers['fatigue'].isdisjoint(workers['distraction']))

    def test_call_label_shared_without_changing_message_class(self):
        stream = DriveSession()
        for ms in range(0, 2100, 100):
            data = stream.update(observation(ms, "open_eye", 2 if ms < 1000 else 3))
            self.assertEqual(data["behavior"], "講電話")
        self.assertEqual(data["alerts"], ["phone"])
        self.assertEqual(stream.update(observation(2100, "open_eye", 4))["behavior"], "左手傳訊息")

    def test_mouth_threshold_does_not_weaken_eye_threshold(self):
        stream = DriveSession(min_score=.38, yawn_score=.23, min_count=1, min_yawn_ms=350)
        for ms in (0, 120, 240, 360):
            row = observation(ms, yawn=True)
            for box in row["fatigue"]["detections"]:
                box["confidence"] = .26
            result = stream.update(row)
            self.assertEqual(result["eye"], "無法判讀")
            self.assertEqual(result["alerts"], ["yawn"] if ms == 360 else [])

    def test_yawn_bridges_one_missed_box_only_with_visible_eyes(self):
        for eye, expected in (("open_eye", ["yawn"]), (None, [])):
            stream = DriveSession(min_count=1, min_yawn_ms=350)
            for ms in (0, 120, 240, 360):
                state = stream.update(observation(ms, eye if ms == 240 else "open_eye", 0, ms != 240))
            self.assertEqual(state["alerts"], expected)

    def test_zoom_keeps_original_eye_boxes_and_only_adds_mouth_below_eyes(self):
        def predict(frame, ms):
            boxes = [dict(label="open_eye", confidence=.9, xyxy=[x,100,x+10,110]) for x in (100,150)]
            if frame.shape[0] == 200:
                boxes = [dict(label="yawning", confidence=.33, xyxy=[80,y,120,y+20]) for y in (20,100)]
            return dict(valid=True, timestamp_ms=ms, detections=boxes)

        result = with_mouth_zoom(predict,.38,.23)(np.zeros((480,640,3), np.uint8), 0)
        self.assertEqual(len(result["detections"]), 3)
        self.assertEqual(result["detections"][-1]["xyxy"], [110,141,150,161])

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
