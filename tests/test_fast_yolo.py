"""CPU checks for the dashboard's dynamic-shape TensorRT adapter."""
import unittest

import numpy as np

from src.fast_yolo import letterbox, postprocess


class TestRawHead(unittest.TestCase):
    def test_letterbox_padding_and_original_coordinates(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        image = letterbox(frame, 416)
        self.assertEqual(image.shape, (320, 416, 3))
        self.assertTrue((image[:4] == 114).all())
        self.assertTrue((image[4:316] == 0).all())
        self.assertTrue((image[316:] == 114).all())
        self.assertEqual(letterbox(frame[:, :480], 640).shape, (640, 640, 3))
        raw = np.array([[208, 160, 208, 156, .95]], dtype=np.float32).T
        res = postprocess(raw, image.shape[:2], (480, 640), {0:'a'}, False, .35, None)
        np.testing.assert_allclose(res.boxes.xyxy, [[160, 120, 480, 360]], atol=.001)
        self.assertEqual(res.orig_shape, (480,640))

    def test_winner_then_filter_and_class_aware_suppression(self):
        raw = np.array([[20,20,16,16, .9,.85], [20,20,16,16, .1,.8],
                        [20,20,16,16, .75,.1], [46,46,4,4, .1,.2]], dtype=np.float32).T
        def detect(classes=None):
            return postprocess(raw, (64,64), (64,64), {0:'a',1:'b'}, False, .2, classes)
        self.assertEqual(detect().boxes.cls.tolist(), [0,1])
        obj = detect([1])
        self.assertEqual(obj.boxes.cls.tolist(), [1])
        self.assertAlmostEqual(obj.boxes.conf[0], .8)
        self.assertEqual(detect([]).boxes.xyxy.shape, (0,4))

    def test_pose_clamp_low_scores_and_no_stale_data(self):
        raw = np.zeros((56,1), np.float32)
        raw[:5,0] = [16,16,36,40,.8]
        raw[5:11,0] = [12,9,.45,24,28,.7]
        def pose():
            return postprocess(raw,(32,32),(32,32),{0:'person'},True,.25,None)
        result = pose()
        raw[:] = 0
        self.assertEqual(result.boxes.xyxy.tolist(), [[0,0,32,32]])
        np.testing.assert_allclose(result.keypoints.data[0,:2], [[0,0,.45],[24,28,.7]])
        self.assertEqual(pose().keypoints.data.shape, (0,17,3))
