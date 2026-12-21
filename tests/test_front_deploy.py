"""Offline checks for front export publishing and the optional inference device."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import sys

import numpy as np

from src.distraction import model
from src.fatigue import deploy
from src.monitor import load_predictors


class FrontDeployment(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "eyes.pt"
        self.source.write_bytes(b"front")
        self.side = self.root / "side.pt"
        self.side.write_bytes(b"side")

    @staticmethod
    def fake_export(source, folder):
        path = folder / "front.onnx"
        path.write_bytes(b"onnx")
        return path, list(reversed(deploy.LABELS))

    @patch.object(deploy, "smoke_test")
    def test_build_preserves_label_order_and_checks_digest(self, smoke):
        with patch.object(deploy, "export_onnx", self.fake_export):
            model = deploy.deploy(self.source, self.root / "transfer")
        engine = Mock()
        engine.onnx2engine.side_effect = lambda _, **kw: kw["output_file"].write_bytes(b"engine")
        with patch.dict(sys.modules, {"ultralytics.utils.export.engine": engine}), \
                patch("torch.cuda.is_available", return_value=True):
            result = deploy.deploy(model, self.root / "board")
        options = engine.onnx2engine.call_args.kwargs
        self.assertTrue(options["half"])
        self.assertEqual(options["metadata"]["names"][0], deploy.LABELS[-1])
        self.assertEqual(smoke.call_count, 2)
        self.assertTrue(deploy.verify(result)["fp16_requested"])
        result.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            load_predictors(result, self.side)
        with self.assertRaises(FileExistsError):
            deploy.deploy(model, result.parent)

    def test_no_output_after_failed_prediction(self):
        out = self.root / "transfer"
        with patch.object(deploy, "export_onnx", self.fake_export), \
                patch.object(deploy, "smoke_test", side_effect=ValueError), self.assertRaises(ValueError):
            deploy.deploy(self.source, out)
        self.assertEqual(list(out.iterdir()), [])

    def test_device_is_applied_to_both_checkpoints(self):
        ultra = Mock()
        detector = ultra.YOLO.return_value
        detector.predict.return_value = [Mock(boxes=None)]
        with patch.dict(sys.modules, {"ultralytics": ultra}), \
                patch.object(model, "load_inference_model") as load:
            face, action = load_predictors(self.source, self.side, device="cuda:0")
        load.return_value.to.assert_called_once_with("cuda:0")
        self.assertIs(action.args[0], load.return_value.to.return_value)
        with self.assertRaisesRegex(ValueError, "偵測框"):
            face(np.zeros((4, 4, 3), dtype=np.uint8), 0)
        self.assertEqual(detector.predict.call_args.kwargs["device"], "cuda:0")
