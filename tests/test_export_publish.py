"""Exercise ONNX pair publication with byte fixtures and simulated file errors."""
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from src.distraction.__main__ import _publish_pair, main
from src.distraction.deployment import PROFILES, manifest_path


class ExportPublishTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.destination = Path(tmp.name) / "model.onnx"
        self.pending = self.destination.parent / "pending" / self.destination.name
        self.pending.parent.mkdir()
        self.pending.write_bytes(b"new model")
        manifest_path(self.pending).write_bytes(b"new manifest")

    def existing_pair(self):
        self.destination.write_bytes(b"old model")
        manifest_path(self.destination).write_bytes(b"old manifest")

    def fail_publish(self, target):
        replace = os.replace

        def simulate(source, destination):
            if Path(destination) == target and Path(source) == self.pending.parent / target.name:
                raise PermissionError("simulated replacement failure")
            return replace(source, destination)

        with patch("os.replace", side_effect=simulate), self.assertRaises(PermissionError):
            _publish_pair(self.pending, self.destination)

    def test_replaces_existing_model_and_manifest(self):
        self.existing_pair()
        _publish_pair(self.pending, self.destination)
        self.assertEqual(self.destination.read_bytes(), b"new model")
        self.assertEqual(manifest_path(self.destination).read_bytes(), b"new manifest")

    def test_manifest_failure_restores_existing_pair(self):
        self.existing_pair()
        self.fail_publish(manifest_path(self.destination))
        self.assertEqual(self.destination.read_bytes(), b"old model")
        self.assertEqual(manifest_path(self.destination).read_bytes(), b"old manifest")

    def test_manifest_failure_on_first_export_leaves_no_model(self):
        self.fail_publish(manifest_path(self.destination))
        self.assertFalse(self.destination.exists())
        self.assertFalse(manifest_path(self.destination).exists())

    def test_model_failure_keeps_existing_pair(self):
        self.existing_pair()
        self.fail_publish(self.destination)
        self.assertEqual(self.destination.read_bytes(), b"old model")
        self.assertEqual(manifest_path(self.destination).read_bytes(), b"old manifest")

    def test_blocked_restore_keeps_recovery_file(self):
        self.existing_pair()
        replace = os.replace

        def block_after_model(source, target):
            if Path(source) == self.pending:
                return replace(source, target)
            raise PermissionError("simulated lock")

        with patch("os.replace", side_effect=block_after_model), self.assertRaises(OSError) as error:
            _publish_pair(self.pending, self.destination)
        recovery, = self.destination.parent.glob("previous-*.onnx")
        self.assertIn(str(recovery), str(error.exception))
        self.assertEqual(recovery.read_bytes(), b"old model")
        self.assertEqual(manifest_path(self.destination).read_bytes(), b"old manifest")

    def test_cli_rejects_both_logit_drift_and_near_tie_class_flip(self):
        self.existing_pair()
        image = self.destination.with_suffix(".png")
        Image.new("RGB", (24, 16), (124, 116, 104)).save(image)
        model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 10)).eval()
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        model.profile = "sam_dd"
        model.codes, model.labels = PROFILES[model.profile]
        args = ["classify", str(self.destination.with_suffix(".pt")), str(image), "--export-onnx"]
        for index, delta in ((0, 0.01), (1, 1e-6)):
            scores = np.zeros((1, 10), dtype=np.float32)
            scores[0, index] = delta
            with (self.subTest(index=index), patch("sys.argv", args),
                  patch("src.distraction.__main__.load_inference_model", return_value=model),
                  patch("src.distraction.__main__.run_logits", return_value=scores),
                  patch("sys.stderr", new_callable=io.StringIO) as stderr,
                  patch("sys.stdout", new_callable=io.StringIO) as stdout,
                  self.assertRaises(SystemExit) as error):
                main()
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(stdout.getvalue(), "")
            message = stderr.getvalue()
            self.assertIn(f"PyTorch=sam0，ONNX=sam{index}", message)
            self.assertIn("rtol=atol=0.0001", message)
            self.assertIn("最大絕對差", message)
            self.assertEqual(self.destination.read_bytes(), b"old model")
            self.assertEqual(manifest_path(self.destination).read_bytes(), b"old manifest")
