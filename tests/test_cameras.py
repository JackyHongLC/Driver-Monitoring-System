"""Synthetic captures only. No camera hardware or weights required."""
from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from src.cameras import check_sync, main, open_pair, read_pair


def camera():
    cap = Mock()
    cap.isOpened.return_value = cap.grab.return_value = True
    cap.retrieve.return_value = True, np.zeros((8, 12, 3), dtype=np.uint8)
    return cap


class CameraTest(unittest.TestCase):
    def setUp(self):
        self.front, self.side = camera(), camera()
        factory = patch("src.cameras.cv2.VideoCapture", side_effect=[self.front, self.side])
        self.open = factory.start()
        self.addCleanup(factory.stop)

    def cli(self, times):
        args = ["cameras", "--front", "0", "--side", "1", "--samples", str(len(times) // 2),
                "--tolerance-ms", "20"]
        out = io.StringIO()
        with patch("sys.argv", args), redirect_stdout(out), \
                patch("src.cameras.time.monotonic_ns", side_effect=[t * 1_000_000 for t in times]):
            status = main()
        self.assertEqual(self.open.call_args_list, [call(0), call(1)])
        self.front.release.assert_called_once_with()
        self.side.release.assert_called_once_with()
        return status, json.loads(out.getvalue())

    def test_both_grabs_before_decode_and_distinct_frames(self):
        order = Mock()
        order.attach_mock(self.front, "front")
        order.attach_mock(self.side, "side")
        with patch("src.cameras.time.monotonic_ns", side_effect=[123_999_999, 150_000_000]) as clock:
            order.attach_mock(clock, "clock")
            (ft, face), (st, body) = read_pair(self.front, self.side)
        self.assertEqual(order.mock_calls, [call.front.grab(), call.clock(), call.side.grab(),
                                            call.clock(), call.front.retrieve(), call.side.retrieve()])
        self.assertEqual((ft, st), (123, 150))
        self.assertIs(face, self.front.retrieve.return_value[1])
        self.assertIs(body, self.side.retrieve.return_value[1])
        with self.assertRaises(ValueError):
            read_pair(self.front, self.front)

    def test_boundary_failure_and_recovery(self):
        self.front.grab.side_effect = [False, True, True, True]
        self.side.retrieve.side_effect = [self.side.retrieve.return_value,
                                          (False, self.side.retrieve.return_value[1]),
                                          self.side.retrieve.return_value, self.side.retrieve.return_value]
        status, result = self.cli([0, 100, 110, 200, 300, 321, 400, 420])
        self.assertEqual(status, 0)
        self.assertEqual(self.front.retrieve.call_count, 3)
        self.assertEqual(result["front_readable"], 3)
        self.assertEqual(result["side_readable"], 3)
        self.assertEqual(result["both_readable"], 2)
        self.assertEqual(result["within_tolerance"], 1)
        self.assertEqual(result["over_tolerance"], 1)
        self.assertEqual(result["max_abs_skew_ms"], 21)

    def test_no_readable_pair(self):
        self.side.retrieve.side_effect = [(True, f) for f in (
            None, np.empty((0, 2, 3), np.uint8), np.zeros((2, 2), np.uint8),
            np.zeros((2, 2, 4), np.uint8), np.zeros((2, 2, 3), np.float32))]
        status, result = self.cli(range(10))
        self.assertEqual(status, 1)
        self.assertEqual(result["front_readable"], 5)
        self.assertEqual(result["both_readable"], 0)
        self.assertEqual(result["over_tolerance"], 0)
        self.assertIsNone(result["max_abs_skew_ms"])

    def test_all_over_tolerance(self):
        status, result = self.cli([100, 121])
        self.assertEqual(status, 1)
        self.assertEqual(result["over_tolerance"], 1)

    def test_invalid_parameters_never_open_hardware(self):
        for front, side, samples, tolerance in ((1, 1, 2, 0), (-1, 0, 2, 0), (0, 1, 0, 0),
                                                (0, 1, 2, -1), (0, 1, True, 0)):
            with self.assertRaises(ValueError):
                check_sync(front, side, samples=samples, tolerance_ms=tolerance)
        self.open.assert_not_called()

    def test_open_failure_releases_both_devices(self):
        self.side.isOpened.return_value = False
        with self.assertRaisesRegex(ValueError, "攝影機 1"):
            check_sync(0, 1, samples=1, tolerance_ms=0)
        self.front.release.assert_called_once_with()
        self.side.release.assert_called_once_with()

    def test_interrupt_releases_both_devices(self):
        with self.assertRaises(KeyboardInterrupt):
            with open_pair(2, 3) as (front, side):
                self.assertIs(front, self.front)
                self.assertIs(side, self.side)
                self.assertEqual(self.open.call_args_list, [call(2), call(3)])
                raise KeyboardInterrupt
        self.front.release.assert_called_once_with()
        self.side.release.assert_called_once_with()

    def test_second_constructor_error_releases_first_device(self):
        self.open.side_effect = [self.front, cv2.error("fixture")]
        with self.assertRaises(cv2.error):
            with open_pair(0, 1):
                self.fail("Both cameras must open before yielding")
        self.front.release.assert_called_once_with()
        self.front.grab.assert_not_called()

    def test_decode_error_releases_both_devices(self):
        self.front.retrieve.side_effect = cv2.error("fixture")
        with self.assertRaises(cv2.error):
            check_sync(0, 1, samples=1, tolerance_ms=0)
        self.front.release.assert_called_once_with()
        self.side.release.assert_called_once_with()
