"""Exercise time windows and recovery using deterministic, timestamped observations."""
import unittest

from src.warning.drive import DriveWarnings, ObservationWindow, WarningPolicy


def step(engine, ms, eye=False, side=False, yawn=False, only=None):
    def sample(value):
        return dict(timestamp_ms=ms, state="unknown" if value is None else "pending" if value else "clear")
    row = dict(closed_eye=None if only == "side" else sample(eye),
               distraction=None if only == "front" else sample(side))
    data = dict(alerts=["yawn"] if yawn else [], behavior="低頭" if side else "正常駕駛",
                mouth="打哈欠" if yawn else "未見" if eye is not None else "無法判讀")
    engine.apply(data, row)
    return data


class TestDriveWindows(unittest.TestCase):
    def test_time_weighted_partial_expiry_and_unknown(self):
        w = ObservationWindow(WarningPolicy(window_ms=1000, minimum_ms=250), .2)
        for now, eye in [(0, True), (1, True), (250, False), (1000, False)]:
            m = w.update(now, eye)
        self.assertAlmostEqual(m['ratio'], .25)
        self.assertAlmostEqual(w.update(1100, False)['ratio'], .15)
        self.assertEqual(w.update(1200, None)['valid_ms'], 900)
        m = w.update(1700, False)
        self.assertEqual(m['valid_ms'], 400)
        self.assertFalse(m['ready'])  # Only 40% coverage.
        self.assertEqual(w.update(2500, False)['positive_ms'], 0)

    def test_repeated_short_events_both_views(self):
        engine = DriveWarnings(WarningPolicy(), 600)
        for ms in range(0, 10000, 100):
            data = step(engine, ms, ms % 1000 < 200, ms % 1000 < 300)
            self.assertFalse(data['alerts'])
        data = step(engine, 10000, True, True)
        self.assertEqual(data['alerts'], ['perclos', 'frequent'])
        self.assertEqual(data['metrics']['front']['ratio'], .2)
        self.assertEqual(data['metrics']['side']['ratio'], .3)
        for ms in (10100, 10500, 11000):
            self.assertEqual(step(engine, ms)['alerts'], ['perclos', 'frequent'])
        self.assertFalse(step(engine, 11100)['alerts'])
        self.assertFalse(step(engine, 11200)['alerts'])

    def test_lost_camera_no_disabled_or_unobserved_time(self):
        engine = DriveWarnings(WarningPolicy(), 600)
        for ms in range(0, 2100, 100):
            data = step(engine, ms, None, only="front")
        self.assertEqual(data['alerts'], ['lost'])
        self.assertNotIn('side', data['metrics'])
        self.assertEqual(data['metrics']['front']['missing_count'], 21)
        self.assertIsNone(data['metrics']['front']['ratio'])
        self.assertEqual(step(engine, 2100, only='front')['active_warnings']['lost']['recovery_ms'], 0)
        step(engine, 2600, only='front')
        self.assertFalse(step(engine, 3100, only='front')['alerts'])
        data = step(engine, 4000, None, only="front")
        self.assertEqual(data['metrics']['front']['missing_count'], 1)
        self.assertEqual(data['metrics']['front']['valid_ms'], 0)

    def test_side_loss_does_not_cancel_yawn_and_relapse_restarts_recovery(self):
        engine = DriveWarnings(WarningPolicy(), 600)
        for ms in (0, 500, 1000, 1500, 2000):
            data = step(engine, ms, side=None, yawn=True)
        self.assertEqual(set(data['alerts']), {'sideLost', 'yawn'})
        for ms in (2100, 2500, 2900):
            data = step(engine, ms)
        self.assertEqual(data['active_warnings']['sideLost']['recovery_ms'], 800)
        step(engine, 3000, side=None)
        self.assertEqual(step(engine, 3100)['alerts'], ['sideLost'])
        step(engine, 3600)
        self.assertEqual(step(engine, 4100)['alerts'], [])

    def test_invalid_policy(self):
        for options in (dict(window_ms=500), dict(perclos=0), dict(distracted=1.5),
                        dict(recovery_ms=0), dict(missing_ms=-1)):
            with self.assertRaises(ValueError):
                WarningPolicy(**options)
