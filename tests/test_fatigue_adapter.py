"""Synthetic detector outputs only. No camera, external weights or YOLO install."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from src.fatigue.adapter import predict_frame


class FatigueAdapterTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((24, 32, 3), dtype=np.uint8)
        self.boxes = SimpleNamespace(cls=np.array([0., 1., 2.]), conf=np.array([.95, .8, .7]),
                                     xyxy=np.array([[0, 0, 8, 4], [12, 2, 19, 5], [5, 8, 32, 24]]))
        self.result = SimpleNamespace(names={0: "closed_eye", 1: "open_eye", 2: "yawning"},
                                      boxes=self.boxes)
        self.model = Mock()
        self.model.predict.return_value = [self.result]

    def test_front_frame_and_pixel_coordinates(self):
        row = predict_frame(self.model, self.frame, 123)
        self.model.predict.assert_called_once_with(self.frame, conf=0.35, verbose=False)
        self.assertEqual(json.loads(json.dumps(row, allow_nan=False)), {
            "timestamp_ms": 123, "valid": True, "detections": [
                {"label": "closed_eye", "confidence": .95, "xyxy": [0, 0, 8, 4]},
                {"label": "open_eye", "confidence": .8, "xyxy": [12, 2, 19, 5]},
                {"label": "yawning", "confidence": .7, "xyxy": [5, 8, 32, 24]},
            ],
        })

    def test_missing_frame_and_no_boxes_are_distinct(self):
        for frame in (None, self.frame[:0]):
            self.assertEqual(predict_frame(self.model, frame, 100),
                             {"timestamp_ms": 100, "valid": False, "detections": None})
        self.model.predict.assert_not_called()
        self.result.boxes = SimpleNamespace(cls=np.empty(0), conf=np.empty(0), xyxy=np.empty((0, 4)))
        self.assertEqual(predict_frame(self.model, self.frame, 200),
                         {"timestamp_ms": 200, "valid": True, "detections": []})

    def test_malformed_input_stops_before_inference(self):
        for frame, time in ((self.frame[:, :, 0], 1), (self.frame.astype(float), 1),
                            (self.frame, -1), (None, True)):
            with self.assertRaises(ValueError):
                predict_frame(self.model, frame, time)
        self.model.predict.assert_not_called()

    def test_invalid_output_cannot_look_like_no_detection(self):
        for field, value in (("cls", np.array([0., 1., 3.])), ("conf", np.array([.9])),
                             ("conf", np.array([.9, .8, np.nan])), ("xyxy", np.array([[0, 0, 33, 3]]))):
            original = getattr(self.boxes, field)
            setattr(self.boxes, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                predict_frame(self.model, self.frame, 0)
            setattr(self.boxes, field, original)
        self.result.orig_shape = (32, 24)
        with self.assertRaises(ValueError):
            predict_frame(self.model, self.frame, 0)
        self.result.orig_shape = (24, 32)
        self.result.names[1] = "other"
        with self.assertRaises(ValueError):
            predict_frame(self.model, self.frame, 0)
        self.result.boxes = None
        with self.assertRaises(ValueError):
            predict_frame(self.model, self.frame, 0)
