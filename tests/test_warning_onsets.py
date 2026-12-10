"""Count new warning channels independently, without audio or hardware."""
import unittest

from src.warning.onsets import WarningOnsets


def channel(state, time):
    if state is None:
        return None
    elapsed = {"unknown": None, "clear": 0, "pending": 0, "warning": 100}[state]
    return dict(timestamp_ms=time, state=state, elapsed_ms=elapsed)


def transitions(states):
    detector = WarningOnsets()
    starts = []
    for index, (eye, side) in enumerate(states, 1):
        time = index * 100
        row = dict(timestamp_ms=time, closed_eye=channel(eye, time), distraction=channel(side, time))
        starts.append(detector.update(row))
    return starts, detector.counts


class WarningOnsetsTest(unittest.TestCase):
    def test_simultaneous_start_is_ordered_and_does_not_repeat(self):
        states = [("pending", "pending"), ("warning", "warning"),
                  (None, "warning"), ("warning", None), ("warning", "warning")]
        starts, counts = transitions(states)
        self.assertEqual(starts, [(), ("closed_eye", "distraction"), (), (), ()])
        self.assertEqual(counts, {"closed_eye": 1, "distraction": 1})

    def test_only_the_channel_leaving_warning_can_restart(self):
        for reset in ("unknown", "pending", "clear"):
            with self.subTest(reset=reset):
                states = [("warning", "clear"), ("warning", "warning"), (reset, "warning"),
                          ("warning", "warning"), ("warning", reset), ("warning", "warning")]
                starts, counts = transitions(states)
                self.assertEqual(starts, [
                    ("closed_eye",), ("distraction",), (), ("closed_eye",), (), ("distraction",),
                ])
                self.assertEqual(counts, {"closed_eye": 2, "distraction": 2})
