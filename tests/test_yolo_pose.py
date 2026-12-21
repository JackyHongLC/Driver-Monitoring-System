import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from src.distraction.demo import prepare
from src.distraction.yolo_pose import (
    BOTTLE_CLASS,
    LEFT_EAR,
    LEFT_EYE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    PERSON_CLASS,
    PHONE_CLASS,
    RIGHT_EAR,
    RIGHT_EYE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    YoloPoseDistraction,
    classify_scene,
)
from src.warning.replay import preview


def make_pose(nose=(320, 180), le=(355, 180), re=(285, 180),
              ls=(390, 290), rs=(250, 290), lw=(410, 400), rw=(230, 400)):
    kps = [[0.0, 0.0, 0.0] for _ in range(17)]
    mapping = {
        NOSE: nose,
        LEFT_EYE: (nose[0] + 15, nose[1] - 10),
        RIGHT_EYE: (nose[0] - 15, nose[1] - 10),
        LEFT_EAR: le,
        RIGHT_EAR: re,
        LEFT_SHOULDER: ls,
        RIGHT_SHOULDER: rs,
        LEFT_WRIST: lw,
        RIGHT_WRIST: rw,
    }
    for idx, pt in mapping.items():
        if pt is not None:
            kps[idx] = [float(pt[0]), float(pt[1]), 0.9]
    return kps


class YoloPoseDistractionTest(unittest.TestCase):
    SHAPE = (480, 640, 3)
    BOX = (200.0, 100.0, 440.0, 460.0)

    def test_small_phone_prediction_requires_full_size_confirmation(self):
        class Boxes(SimpleNamespace):
            def __len__(self):
                return len(self.cls)

        def result(classes):
            boxes = np.array([[200, 350, 245, 400]] * len(classes))
            return SimpleNamespace(boxes=Boxes(
                cls=np.array(classes), conf=np.full(len(classes), .72), xyxy=boxes))

        for candidate, confirmed, expected in [(False, False, "sam0"), (True, False, "sam0"),
                                                (True, True, "sam5")]:
            engine = YoloPoseDistraction.__new__(YoloPoseDistraction)
            engine.device, engine.half = "cpu", False
            engine.imgsz, engine.pose_imgsz = 416, 320
            engine.det_model, engine.pose_model = Mock(), Mock()
            engine.pose_model.predict.return_value = [SimpleNamespace(boxes=None)]
            classes = [PERSON_CLASS, PHONE_CLASS] if candidate else [PERSON_CLASS]
            engine.det_model.predict.side_effect = [
                [result(classes)], [result([PHONE_CLASS] if confirmed else [])]]
            data = engine.predict_frame(np.zeros(self.SHAPE, np.uint8), 0)
            self.assertEqual(data["class_id"], expected)
            self.assertEqual([c.kwargs["imgsz"] for c in engine.det_model.predict.call_args_list],
                             [416, 640] if candidate else [416])

    def test_weak_phone_box_does_not_become_high_confidence_texting(self):
        objects = [dict(cls=PHONE_CLASS, conf=.252, xyxy=(55, 300, 230, 485))]
        self.assertEqual(classify_scene(objects, make_pose(), self.BOX, self.SHAPE, 0)["class_id"], "sam0")

    def test_normal_posture_and_valid_sam_dd_schema(self):
        out = classify_scene([], make_pose(), self.BOX, self.SHAPE, 100)
        self.assertEqual(out["class_id"], "sam0")
        self.assertEqual(out["label"], "正常駕駛")
        self.assertGreaterEqual(out["confidence"], 0.85)
        self.assertAlmostEqual(sum(out["probabilities"].values()), 1.0, places=6)
        self.assertEqual(prepare([out], example=False)["profile"], "sam_dd")

    def test_phone_in_hand_classifies_texting_left_or_right(self):
        pose = make_pose(lw=(400, 370), rw=(230, 380))
        right_phone = [{"cls": PHONE_CLASS, "conf": 0.65, "xyxy": (210, 340, 260, 410)}]
        out_r = classify_scene(right_phone, pose, self.BOX, self.SHAPE, 0)
        self.assertEqual(out_r["class_id"], "sam5")
        self.assertGreaterEqual(out_r["confidence"], 0.80)

        left_phone = [{"cls": PHONE_CLASS, "conf": 0.65, "xyxy": (380, 340, 430, 410)}]
        out_l = classify_scene(left_phone, pose, self.BOX, self.SHAPE, 100)
        self.assertEqual(out_l["class_id"], "sam4")

    def test_phone_near_ear_classifies_calling(self):
        pose = make_pose(rw=(280, 195))
        phone = [{"cls": PHONE_CLASS, "conf": 0.50, "xyxy": (265, 160, 295, 220)}]
        out = classify_scene(phone, pose, self.BOX, self.SHAPE, 0)
        self.assertEqual(out["class_id"], "sam3")
        self.assertGreaterEqual(out["confidence"], 0.80)

    def test_bottle_on_desk_is_ignored_but_raised_bottle_is_drinking(self):
        pose = make_pose()
        desk_bottle = [{"cls": BOTTLE_CLASS, "conf": 0.80, "xyxy": (550, 360, 610, 460)}]
        out_desk = classify_scene(desk_bottle, pose, self.BOX, self.SHAPE, 0)
        self.assertEqual(out_desk["class_id"], "sam0")

        face_bottle = [{"cls": BOTTLE_CLASS, "conf": 0.70, "xyxy": (300, 180, 345, 260)}]
        out_drink = classify_scene(face_bottle, pose, self.BOX, self.SHAPE, 100)
        self.assertEqual(out_drink["class_id"], "sam1")
        self.assertGreaterEqual(out_drink["confidence"], 0.80)

    def test_looking_down_is_detected_without_phone(self):
        pose = make_pose(nose=(320, 235), le=(355, 175), re=(285, 175), ls=(390, 270), rs=(250, 270))
        out = classify_scene([], pose, self.BOX, self.SHAPE, 0)
        self.assertEqual(out["class_id"], "sam9")
        self.assertGreaterEqual(out["confidence"], 0.75)

    def test_empty_frame_becomes_low_confidence_unknown_in_warning_timer(self):
        out = classify_scene([], None, None, self.SHAPE, 0)
        self.assertEqual(out["class_id"], "sam0")
        self.assertLess(out["confidence"], 0.5)
        rows = [dict(timestamp_ms=0, skew_ms=0,
                     fatigue=dict(timestamp_ms=0, valid=True, detections=[]),
                     distraction=out)]
        (warn,) = list(preview(rows, eye_ms=1000, distraction_ms=2000, max_gap_ms=350, min_score=0.7))
        self.assertEqual(warn["distraction"]["state"], "unknown")

    def test_person_box_without_pose_still_counts_as_normal_driving(self):
        person = [{"cls": PERSON_CLASS, "conf": 0.85, "xyxy": self.BOX}]
        out = classify_scene(person, None, None, self.SHAPE, 0)
        self.assertEqual(out["class_id"], "sam0")
        self.assertGreaterEqual(out["confidence"], 0.85)

    def test_dashboard_custom_yawn_threshold_detects_mid_confidence_yawn(self):
        import base64
        import cv2
        import numpy as np
        from src.dashboard import Dashboard

        def face(frame, ms):
            boxes = [dict(label="open_eye", confidence=0.8), dict(label="yawning", confidence=0.45)]
            return dict(timestamp_ms=ms, valid=True, detections=boxes)

        def side(frame, ms):
            if frame is None:
                return dict(timestamp_ms=ms, valid=False, class_id=None, label=None,
                            confidence=None, probabilities=None)
            return classify_scene([], make_pose(), self.BOX, self.SHAPE, ms)

        app = Dashboard(face, side, session_options=dict(min_score=0.38, min_yawn_ms=350, min_count=1, max_gap_ms=600))
        jpeg = base64.b64encode(cv2.imencode(".jpg", np.arange(192, dtype=np.uint8).reshape(8, 8, 3))[1]).decode()
        for ms in (0, 200, 400):
            res = app.process(dict(session="yawn-test", front=dict(ms=ms, jpeg=jpeg)))
        self.assertEqual(res["mouth"], "打哈欠")
        self.assertIn("yawn", res["alerts"])


if __name__ == "__main__":
    unittest.main()
