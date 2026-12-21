"""Synthetic front-camera observations only. No detector or video required."""
import unittest

from src.warning.yawns import analyze
from test_warning import sample


OPTIONS = dict(min_yawn_ms=100, separation_ms=100, max_gap_ms=100,
               window_ms=400, min_count=2, min_score=.75)


def run(rows, **options):
    return list(analyze(rows, **(OPTIONS | options)))


def yawn(time):
    return sample(time, ("yawning",))


def weak(time, labels):
    row = sample(time, labels)
    row["fatigue"]["detections"][-1]["confidence"] = .74
    return row


def events(data):
    return [row["timestamp_ms"] for row in data if row["new_event"]]


class YawnTest(unittest.TestCase):
    def test_multiple_boxes_and_sustained_yawn_count_once(self):
        rows = [sample(t, ("open_eye", "yawning", "yawning")) for t in (0, 99, 100, 200, 300)]
        data = run(rows, min_score=.9)
        self.assertEqual(events(data), [100])
        self.assertEqual([r["count"] for r in data], [0, 0, 1, 1, 1])
        self.assertFalse(any(r["frequent"] for r in data))
        for key, kind in (("new_event", bool), ("count", int), ("frequent", bool)):
            self.assertIs(type(data[-1][key]), kind)

    def test_rearm_and_half_open_frequency_window(self):
        rows = [yawn(0), yawn(100), sample(150, ("open_eye",)), sample(250),
                yawn(300), yawn(400), sample(499, None), sample(500, None)]
        data = run(rows)
        self.assertEqual(events(data), [100, 400])
        self.assertEqual(data[-2]["state"], "unknown")
        self.assertEqual([r["count"] for r in data[-3:]], [2, 2, 1])
        self.assertEqual([r["frequent"] for r in data[-3:]], [True, True, False])

    def test_unknown_interrupts_both_timers_without_rearming(self):
        for labels in (None, (), ("open_eye",), ("open_eye", "yawning")):
            with self.subTest(labels=labels):
                def missing(time):
                    return weak(time, labels) if labels else sample(time, labels)

                data = run([yawn(0), missing(50), yawn(100), yawn(200)])
                self.assertEqual(data[1]["state"], "unknown")
                self.assertEqual(events(data), [200])
                # A dubious frame between two eye observations cannot finish separation.
                data = run([yawn(0), yawn(100), sample(150), missing(200),
                            sample(250), yawn(300), yawn(400)])
                self.assertEqual(events(data), [100])

    def test_long_gap_breaks_duration_and_separation(self):
        data = run([yawn(0), yawn(101), yawn(201), sample(250), sample(351),
                    yawn(400), yawn(500)])
        self.assertEqual(events(data), [201])
        self.assertEqual(events(run([yawn(0), yawn(100), sample(150), sample(249),
                                     yawn(300), yawn(400)])), [100])

    def test_side_only_rows_are_skipped_and_front_clock_is_preserved(self):
        first = yawn(0)
        first["fatigue"]["timestamp_ms"] = 5
        first["skew_ms"] = -5
        side = dict(sample(50, eyes=None, skew=None), unpaired_view="side")
        data = run([first, side, yawn(100), yawn(105)])
        self.assertEqual([r["timestamp_ms"] for r in data], [5, 100, 105])
        self.assertEqual(events(data), [105])

    def test_invalid_parameters(self):
        for key, value in (("min_yawn_ms", 0), ("separation_ms", -1), ("max_gap_ms", 0),
                           ("window_ms", 0), ("min_count", 0), ("min_score", float("nan")),
                           ("min_score", 1.1)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                run([yawn(0)], **{key: value})
