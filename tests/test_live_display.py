"""Draw synthetic warnings in memory. All OpenCV window calls are mocked."""
import unittest
from unittest.mock import DEFAULT, patch

import cv2
import numpy as np

from src.distraction.deployment import PROFILES
from src.ui.display import main, window
from src.ui.panel import ACTION_NAMES, render_panel
from src.ui.warnings import example_rows


class LiveDisplayTest(unittest.TestCase):
    def setUp(self):
        display = patch.dict("os.environ", {"DISPLAY": ":mock"})
        display.start()
        self.addCleanup(display.stop)
        gui = patch.multiple(cv2, namedWindow=DEFAULT, imshow=DEFAULT, waitKey=DEFAULT,
                             destroyWindow=DEFAULT, destroyAllWindows=DEFAULT,
                             getWindowProperty=DEFAULT, VideoCapture=DEFAULT)
        self.gui = gui.start()
        self.addCleanup(gui.stop)
        self.gui["getWindowProperty"].return_value = 1
        self.gui["VideoCapture"].side_effect = AssertionError("No camera access in display tests")
        self.rows = example_rows()

    def test_disabled_does_not_touch_gui(self):
        with window(False) as show:
            self.assertIs(show(self.rows[0]), True)
        for function in self.gui.values():
            function.assert_not_called()

    def test_exit_keys_and_cleanup(self):
        for key in (27, ord("q"), ord("Q")):
            with self.subTest(key=key):
                for function in self.gui.values():
                    function.reset_mock()
                self.gui["waitKey"].side_effect = [-1, ord("x"), key]
                with window(True) as show:
                    self.assertIs(show(self.rows[0]), True)
                    self.assertIs(show(self.rows[1]), True)
                    self.assertIs(show(self.rows[2]), False)
                self.gui["namedWindow"].assert_called_once()
                name = self.gui["namedWindow"].call_args.args[0]
                self.assertEqual(self.gui["imshow"].call_count, 3)
                self.gui["destroyWindow"].assert_called_once_with(name)

    def test_closed_window_stops_without_an_exit_key(self):
        self.gui["waitKey"].return_value = -1
        for value in (0, -1, cv2.error("window gone")):
            self.gui["getWindowProperty"].side_effect = [value]
            with self.subTest(value=value), window(True) as show:
                self.assertIs(show(self.rows[0]), False)

    def test_demo_uses_only_synthetic_rows_and_accepts_early_exit(self):
        self.gui["waitKey"].side_effect = [-1, ord("q")]
        main()
        self.gui["VideoCapture"].assert_not_called()
        self.assertEqual(self.gui["imshow"].call_count, 2)
        panel = self.gui["imshow"].call_args.args[1]
        action = dict(class_id="c0", label="正常駕駛", confidence=.91)
        yawn = dict(count=0, state="pending", frequent=False)
        np.testing.assert_array_equal(panel, render_panel(self.rows[1], example=True, action=action,
                                                         yawn=yawn, yawn_window_ms=4000))
        self.gui["destroyWindow"].assert_called_once()

    def test_yawn_count_keeps_history_when_unknown_but_clears_on_side_only_row(self):
        event = dict(count=1, state="unknown", frequent=False)
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            render_panel(self.rows[10], yawn=event, yawn_window_ms=4000)
            self.assertIn("Yawn candidates: 1 in 4s   Unknown", [c.args[1] for c in draw.call_args_list])
        missing = dict(self.rows[10], closed_eye=None)
        np.testing.assert_array_equal(render_panel(missing, yawn=event, yawn_window_ms=4000),
                                      render_panel(missing))

    def test_side_card_uses_profile_label_and_keeps_low_confidence_unknown(self):
        labels = {label for _, names in PROFILES.values() for label in names}
        self.assertEqual(set(ACTION_NAMES), labels)
        self.assertTrue(all(name.isascii() for name in ACTION_NAMES.values()))
        unknown = next(row for row in self.rows if row["distraction"] and
                       row["distraction"]["state"] == "unknown")
        for code, label, name in (("c1", "右手傳訊息", "Texting (right)"), ("sam1", "喝水", "Drinking water")):
            action = dict(class_id=code, label=label, confidence=.6123)
            with self.subTest(code=code), patch.object(cv2, "putText", wraps=cv2.putText) as draw:
                panel = render_panel(unknown, action=action)
                words = {call.args[1] for call in draw.call_args_list}
                self.assertTrue({"UNKNOWN", "LOW CONFIDENCE", code, name, "61.2%"} <= words)
                self.assertEqual(panel.shape, (400, 960, 3))

    def test_missing_side_never_displays_an_action(self):
        missing = next(row for row in self.rows if row["distraction"] is None)
        action = dict(class_id="c1", label="右手傳訊息", confidence=.82)
        np.testing.assert_array_equal(render_panel(missing, action=action), render_panel(missing))
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            render_panel(self.rows[11])  # Side read failed.
            words = {call.args[1] for call in draw.call_args_list}
            self.assertIn("UNKNOWN", words)
            self.assertNotIn("LOW CONFIDENCE", words)
            self.assertFalse(any("%" in word for word in words))

    def test_render_failure_still_closes_window(self):
        self.gui["imshow"].side_effect = RuntimeError("simulated failure")
        with self.assertRaisesRegex(RuntimeError, "simulated failure"):
            with window(True) as show:
                show(self.rows[0])
        self.gui["destroyWindow"].assert_called_once()

    def test_panel_distinguishes_example_unknown_and_missing_sample(self):
        unknown = next(row for row in self.rows if row["distraction"] is not None
                       and row["distraction"]["state"] == "unknown")
        missing = dict(unknown, distraction=None)  # same timestamp and front state
        warning = next(row for row in self.rows if all(
            row[key] and row[key]["state"] == "warning" for key in ("closed_eye", "distraction")))
        panels = [render_panel(row, example=True) for row in (unknown, missing, warning)]
        live = render_panel(warning, example=False)
        for image in [*panels, live]:
            self.assertEqual(image.dtype, np.uint8)
            self.assertEqual(image.ndim, 3)
            self.assertEqual(image.shape[-1], 3)
            self.assertGreater(image.size, 0)
        self.assertFalse(np.array_equal(panels[0], panels[1]))
        self.assertFalse(np.array_equal(panels[2], live))
