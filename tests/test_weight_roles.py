"""Check dual-model weight assignments without loading real checkpoints."""
from contextlib import ExitStack
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src.check_weights import main
from src.monitor import load_predictors


class WeightRolesTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        self.front, self.side = root / "a.pt", root / "b.pt"
        self.front.write_bytes(b"synthetic eyes")
        self.side.write_bytes(b"synthetic actions")
        self.load_side = stack.enter_context(patch("src.distraction.model.load_inference_model"))
        self.ultralytics = Mock()
        stack.enter_context(patch.dict("sys.modules", {"ultralytics": self.ultralytics}))

    def test_renamed_copy_is_rejected_before_either_loader_runs(self):
        self.side.write_bytes(self.front.read_bytes())
        with self.assertRaises(ValueError):
            load_predictors(self.front, self.side)
        self.load_side.assert_not_called()
        self.ultralytics.YOLO.assert_not_called()

    def test_known_models_in_wrong_roles_point_to_correct_option(self):
        known = {
            sha256(self.front.read_bytes()).hexdigest(): ("fatigue", "YOLOv8n"),
            sha256(self.side.read_bytes()).hexdigest(): ("distraction", "MobileNetV3-Small"),
        }
        custom = self.front.with_name("custom.pt")
        custom.write_bytes(b"local checkpoint")
        with patch.dict("src.check_weights.KNOWN", known, clear=True):
            for front, side, hint in ((self.side, self.front, "--distraction"),
                                      (self.side, custom, "--distraction"),
                                      (custom, self.front, "--fatigue")):
                with self.subTest(front=front, side=side), self.assertRaisesRegex(ValueError, hint):
                    load_predictors(front, side)
        self.load_side.assert_not_called()
        self.ultralytics.YOLO.assert_not_called()

    def test_distinct_unregistered_checkpoints_use_original_loaders(self):
        with patch.dict("src.check_weights.KNOWN", {}, clear=True):
            face, action = load_predictors(self.front, self.side)
        self.ultralytics.YOLO.assert_called_once_with(str(self.front.resolve()))
        self.load_side.assert_called_once_with(self.side)
        self.assertTrue(callable(face) and callable(action))


class WeightTransferTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.front = Path(tmp.name) / "正面 model.pt"
        self.side = Path(tmp.name) / "best.pt"
        self.front.write_bytes(b"eyes")
        self.side.write_bytes(b"actions")
        self.known = {sha256(b"eyes").hexdigest(): ("fatigue", "YOLOv8n"),
                      sha256(b"actions").hexdigest(): ("distraction", "MobileNetV3-Small")}

    def test_cli_identifies_renamed_pair_without_recording_paths(self):
        args = ["check", "--fatigue", str(self.front), "--distraction", str(self.side)]
        with patch.dict("src.check_weights.KNOWN", self.known, clear=True), patch("sys.argv", args), \
                patch("sys.stdout", new_callable=io.StringIO) as out:
            main()
        expected = {role: dict(model=model, sha256=digest)
                    for digest, (role, model) in self.known.items()}
        self.assertEqual(json.loads(out.getvalue()), expected)

    def test_changed_bytes_never_print_partial_success(self):
        self.side.write_bytes(b"actions!")
        args = ["check", "--fatigue", str(self.front), "--distraction", str(self.side)]
        with patch.dict("src.check_weights.KNOWN", self.known, clear=True), patch("sys.argv", args), \
                patch("sys.stdout", new_callable=io.StringIO) as out, \
                patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(out.getvalue(), "")
        self.assertIn(sha256(b"actions!").hexdigest(), err.getvalue())

    def test_cli_rejects_empty_missing_and_unknown_without_installed_packages(self):
        command = [sys.executable, "-S", "-X", "utf8", "-m", "src.check_weights"]
        for args in ([], ["--distraction", str(self.side.with_name("missing.pt"))],
                     ["--fatigue", str(self.front)]):
            with self.subTest(args=args):
                result = subprocess.run(command + args, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn(b"Traceback", result.stderr)
                self.assertEqual(result.stdout, b"")
