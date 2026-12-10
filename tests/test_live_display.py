"""Draw synthetic warnings in memory. All OpenCV window calls are mocked."""
import unittest
from unittest.mock import DEFAULT, patch

import cv2
import numpy as np

from src.ui.display import main, window
from src.ui.panel import render_panel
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
        np.testing.assert_array_equal(panel, render_panel(self.rows[1], example=True))
        self.gui["destroyWindow"].assert_called_once()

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
