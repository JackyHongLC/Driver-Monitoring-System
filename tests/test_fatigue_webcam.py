from contextlib import ExitStack, redirect_stderr
import io
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.fatigue import webcam


class FatigueWebcamTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.weights = Path("fixture.pt")
        stack.enter_context(patch.object(Path, "is_file", autospec=True,
                                         side_effect=lambda path: path == self.weights))
        self.yolo = Mock()
        stack.enter_context(patch.dict("sys.modules", {"ultralytics": Mock(YOLO=self.yolo)}))
        self.api = {name: stack.enter_context(patch.object(webcam.cv2, name))
                    for name in ("VideoCapture", "namedWindow", "destroyWindow", "imshow", "waitKey")}
        self.capture = self.api["VideoCapture"].return_value
        self.frame = np.zeros((8, 8, 3), np.uint8)
        self.capture.read.return_value = (True, self.frame)
        self.model = self.yolo.return_value
        self.model.predict.return_value = [Mock()]
        self.api["waitKey"].return_value = ord("q")
        stack.enter_context(redirect_stderr(io.StringIO()))

    def test_local_weights_cpu_and_selected_device(self):
        for args, device, camera in (([], "cpu", 0), (["--device", "0", "--camera", "2"], "0", 2)):
            with self.subTest(args=args):
                self.assertEqual(webcam.main(["--weights", str(self.weights), *args]), 0)
                self.yolo.assert_called_with(str(self.weights.resolve()))
                self.api["VideoCapture"].assert_called_with(camera)
                self.model.predict.assert_called_with(self.frame, conf=.35, device=device, verbose=False, save=False)
                self.api["imshow"].assert_called_with(webcam.TITLE, self.model.predict.return_value[0].plot.return_value)
        self.assertEqual(self.capture.release.call_count, 2)
        self.assertEqual(self.api["destroyWindow"].call_count, 2)

    def test_releases_camera_on_failure(self):
        for stage in ("open", "read", "predict"):
            with self.subTest(stage=stage):
                self.capture.reset_mock()
                self.api["destroyWindow"].reset_mock()
                self.capture.isOpened.return_value = stage != "open"
                self.capture.read.return_value = (stage != "read", self.frame)
                self.model.predict.side_effect = RuntimeError("model failure") if stage == "predict" else None
                with self.assertRaises(SystemExit) as error:
                    webcam.main(["--weights", str(self.weights)])
                self.assertEqual(error.exception.code, 2)
                self.capture.release.assert_called_once()
                self.assertEqual(self.api["destroyWindow"].call_count, int(stage != "open"))

    def test_invalid_arguments_do_not_load_model_or_open_camera(self):
        for args in (["--weights", str(self.weights.with_name("missing.pt"))],
                     ["--weights", str(self.weights), "--camera", "-1"]):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                webcam.main(args)
        self.yolo.assert_not_called()
        self.api["VideoCapture"].assert_not_called()
