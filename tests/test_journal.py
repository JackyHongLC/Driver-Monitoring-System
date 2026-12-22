"""Exercise the real dashboard timers and journal with synthetic detector outputs."""
import base64
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.dashboard import Dashboard
from src.distraction.deployment import PROFILES
from src.journal import Journal


def sample(ms, value):
    pixels = np.full((32, 64, 3), value, dtype=np.uint8)
    pixels[:8] = 0  # Avoid the uniform-frame guard.
    return dict(ms=ms, jpeg=base64.b64encode(cv2.imencode(".jpg", pixels)[1]).decode())


class TestJournal(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "data" / "drives.sqlite3"
        self.db = Journal(self.path)
        self.eye, self.yawn, self.action = "open_eye", False, 0

        def front(frame, ms):
            labels = [self.eye] + (["yawning"] if self.yawn else [])
            boxes = [dict(label=k, confidence=.95, xyxy=[8, 8, 24, 16]) for k in labels]
            return dict(timestamp_ms=ms, valid=frame is not None,
                        detections=boxes if frame is not None else None)

        def side(frame, ms):
            codes, labels = PROFILES["sam_dd"]
            return dict(timestamp_ms=ms, valid=True, class_id=codes[self.action],
                        label=labels[self.action], confidence=1.,
                        probabilities={k: float(i == self.action) for i, k in enumerate(codes)})

        self.app = Dashboard(front, side, journal=self.db, session_options=dict(
            max_gap_ms=600, min_count=1, min_yawn_ms=350))
        self.addCleanup(self.app._worker.shutdown)
        self.addCleanup(lambda: self.app._worker.submit(self.db.close_writer).result())

    def submit(self, ms, source="camera", front=80):
        return self.app.process(dict(session="same-id", front=sample(ms, front),
                                     side=sample(ms, 200)), source=source)

    def brightness(self, db, event):
        blob = db.read(photo=event["id"])
        frame = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        return float(frame[16:].mean())

    def test_grades_first_photo_restart_and_recovery(self):
        self.eye = "closed_eye"
        for offset, grade in [(0, None), (299, None), (300, 1), (800, 1), (999, 1),
                              (1000, 2), (1500, 2), (2000, 2), (2500, 2), (3000, 2),
                              (3500, 2), (3999, 2), (4000, 3)]:
            data = self.submit(5000 + offset, front=180 if offset > 1000 else 80)
            self.assertEqual(data["levels"].get("eyes"), grade)
            if grade == 1:
                self.assertFalse(self.db.read(drive=data["drive"])[0]["saved"])
        self.eye = "open_eye"
        self.assertEqual(self.submit(9100)["levels"], {"eyes": 3})
        self.assertEqual(self.submit(9600)["levels"], {"eyes": 3})
        self.assertEqual(self.submit(10100)["levels"], {})
        restored = Journal(self.path)
        drive, = restored.read()
        self.assertEqual(drive["duration"], 5100)
        event, = restored.read(drive=drive["id"])
        self.assertEqual([event[k] for k in ("start", "warned", "escalated", "last", "level")],
                         [0, 1000, 4000, 4000, 3])
        self.assertAlmostEqual(self.brightness(restored, event), 80, delta=3)

    def test_repeated_short_anomalies_trigger_and_persist_ratios(self):
        for ms in range(0, 10100, 100):
            self.eye = "closed_eye" if ms % 1000 < 200 else "open_eye"
            self.action = 5 if ms % 1000 < 300 else 0
            result = self.submit(ms)
        self.assertEqual(result["levels"], {"eyes": 2, "side": 2})
        self.assertEqual(result["alerts"], ["perclos", "frequent"])
        rows = [r for r in self.db.read(drive=result["drive"]) if r["level"] >= 2]
        self.assertEqual({r["reason"] for r in rows}, {"閉眼率偏高", "分心占比偏高"})
        self.assertTrue(all(r["saved"] for r in rows))

    def test_lost_view_does_not_need_a_snapshot_or_count_as_closed(self):
        for ms in range(0, 2100, 100):
            result = self.submit(ms, front=0)
        self.assertEqual(result["levels"], {"lost": 2})
        self.assertNotIn("storage_error", result)
        self.assertEqual(result["metrics"]["front"]["missing_ms"], 2000)
        self.assertIsNone(result["progress"]["eye_ms"])
        event, = self.db.read(drive=result["drive"])
        self.assertEqual((event["kind"], event["warned"], event["saved"]), ("lost", 2000, 0))

    def test_recovery_does_not_escalate_or_duplicate_snapshot(self):
        self.eye = "closed_eye"
        for ms in range(0, 3800, 100):
            self.submit(ms)
        self.eye = "open_eye"
        for ms in range(3800, 4300, 100):
            result = self.submit(ms)
            self.assertEqual(result["levels"], {"eyes": 2})
        self.eye = "closed_eye"
        result = self.submit(4300)
        self.assertEqual(result["levels"], {"eyes": 3})
        event, = self.db.read(drive=result["drive"])
        self.assertEqual((event["warned"], event["escalated"]), (1000, 4300))

    def test_independent_camera_video_and_unlogged_demo(self):
        self.eye = "closed_eye"
        self.assertNotIn("drive", self.submit(0, None))
        self.assertFalse(self.db.read())
        first = self.submit(0)
        self.submit(500)
        replay = self.submit(0, "video")
        self.assertNotEqual(first["drive"], replay["drive"])
        self.assertEqual(self.submit(1000)["levels"], {"eyes": 2})
        self.assertEqual(self.submit(300, "video")["levels"], {"eyes": 1})
        self.assertEqual({d["source"] for d in self.db.read()}, {"camera", "video"})
        self.assertFalse(self.db.read(drive=replay["drive"])[0]["saved"])

    def test_simultaneous_yawn_and_phone_save_the_correct_view(self):
        self.yawn, self.action = True, 5
        for ms in (0, 350, 800, 1200, 1600, 2000):
            result = self.submit(ms)
        self.assertEqual(result["levels"], {"yawn": 2, "side": 2})
        rows = {e["kind"]: e for e in self.db.read(drive=result["drive"])}
        self.assertAlmostEqual(self.brightness(self.db, rows["side"]), 200, delta=3)
        self.assertAlmostEqual(self.brightness(self.db, rows["yawn"]), 80, delta=3)
        self.assertEqual(rows["side"]["reason"], "右手傳訊息")

    def test_blink_invalid_frame_and_long_gap_do_not_join_events(self):
        self.eye = "closed_eye"
        self.submit(0)
        self.submit(150)
        missing = self.submit(200, front=0)
        self.assertFalse(self.db.read(drive=missing["drive"]))
        for ms in (300, 600, 1300, 1600):
            result = self.submit(ms)
        self.assertEqual([(e["start"], e["last"]) for e in self.db.read(drive=result["drive"])],
                         [(300, 600), (1300, 1600)])
        drive, = self.db.read()
        self.assertEqual((drive["valid"], drive["frames"]), (6, 7))
