"""Synthetic camera pairs through live inference callbacks and warning timers."""
import unittest
from unittest.mock import call, patch

import numpy as np

from src.distraction.demo import observations as examples
from src.live import observations
from src.warning.replay import preview


FRONT = np.full((2, 3, 3), 10, dtype=np.uint8)
SIDE = np.full((2, 3, 3), 50, dtype=np.uint8)
SAMPLES = list(examples(None))


def pair(ft, st, face=FRONT, body=SIDE):
    return (ft, face), (st, body)


def warnings(rows):
    return list(preview(rows, eye_ms=200, distraction_ms=200, max_gap_ms=150, min_score=.75))


class LiveTest(unittest.TestCase):
    def fatigue(self, frame, time):
        if frame is not None:
            np.testing.assert_array_equal(frame, FRONT)
        boxes = None if frame is None else [dict(label="closed_eye", confidence=.9)]
        return dict(timestamp_ms=time, valid=frame is not None, detections=boxes)

    def distraction(self, frame, time):
        if frame is not None:
            np.testing.assert_array_equal(frame, SIDE)
        return dict(SAMPLES[2 if frame is None else 1], timestamp_ms=time)

    def collect(self, pairs, tolerance=10):
        front, side = object(), object()
        with patch("src.live.read_pair", side_effect=pairs) as read:
            rows = list(observations(front, side, samples=len(pairs), tolerance_ms=tolerance,
                                     fatigue=self.fatigue, distraction=self.distraction))
        self.assertEqual(read.call_args_list, [call(front, side)] * len(pairs))
        return rows

    def test_boundary_and_source_clocks_drive_independent_timers(self):
        rows = self.collect([pair(9000, 9010), pair(9100, 9105), pair(9200, 9200)])
        self.assertEqual([row["timestamp_ms"] for row in rows], [0, 100, 200])
        self.assertEqual([row["skew_ms"] for row in rows], [10, 5, 0])
        self.assertEqual([row["fatigue"]["timestamp_ms"] for row in rows], [0, 100, 200])
        self.assertEqual([row["distraction"]["timestamp_ms"] for row in rows], [10, 105, 200])
        last = warnings(rows)[-1]
        self.assertEqual(last["closed_eye"]["state"], "warning")
        self.assertEqual(last["distraction"]["state"], "pending")
        self.assertEqual(last["distraction"]["elapsed_ms"], 190)

    def test_outside_tolerance_splits_views_without_reusing_frames(self):
        rows = self.collect([pair(700, 711), pair(800, 805)])
        self.assertEqual([row["timestamp_ms"] for row in rows], [0, 11, 100])
        self.assertEqual([row["skew_ms"] for row in rows], [None, None, 5])
        self.assertEqual(rows[0]["distraction"], self.distraction(None, 0))
        self.assertEqual(rows[1]["fatigue"], self.fatigue(None, 11))
        states = warnings(rows)
        self.assertIsNone(states[0]["distraction"])
        self.assertIsNone(states[1]["closed_eye"])
        self.assertEqual(states[2]["closed_eye"]["elapsed_ms"], 100)
        self.assertEqual(states[2]["distraction"]["elapsed_ms"], 94)

    def test_paired_read_failure_resets_only_the_affected_timer(self):
        for key, missing, other in (("closed_eye", pair(200, 205, face=None), "distraction"),
                                    ("distraction", pair(200, 205, body=None), "closed_eye")):
            with self.subTest(channel=key):
                rows = self.collect([pair(100, 105), missing, pair(300, 305)])
                self.assertEqual(rows[1]["skew_ms"], 5)
                states = warnings(rows)
                self.assertEqual(states[1][key]["state"], "unknown")
                self.assertEqual(states[2][key]["elapsed_ms"], 0)
                self.assertEqual(states[2][other]["state"], "warning")

    def test_unpaired_failed_front_does_not_reset_side_timer(self):
        rows = self.collect([pair(100, 105), pair(200, 211, face=None), pair(300, 305)])
        self.assertEqual([row.get("unpaired_view") for row in rows], [None, "front", "side", None])
        states = warnings(rows)
        self.assertEqual(states[1]["closed_eye"]["state"], "unknown")
        self.assertIsNone(states[1]["distraction"])
        self.assertIsNone(states[2]["closed_eye"])
        self.assertEqual(states[2]["distraction"]["elapsed_ms"], 106)
        self.assertEqual(states[3]["closed_eye"]["elapsed_ms"], 0)
        self.assertEqual(states[3]["distraction"]["state"], "warning")

    def test_bad_settings_rejected_before_reading(self):
        with patch("src.live.read_pair") as read:
            for count, tolerance in ((0, 10), (-1, 10), (1, -1)):
                with self.subTest(count=count, tolerance=tolerance), self.assertRaises(ValueError):
                    list(observations(object(), object(), samples=count, tolerance_ms=tolerance,
                                      fatigue=self.fatigue, distraction=self.distraction))
            read.assert_not_called()

    def test_duplicate_or_backwards_times_are_rejected(self):
        for ft, st in ((100, 105), (90, 95), (120, 119)):
            with self.subTest(ft=ft, st=st), self.assertRaises(ValueError):
                self.collect([pair(100, 105), pair(ft, st)])
