import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import yaml

from training.train_fatigue import parser, train


class LocalFatigueTraining(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "config" / "data.yaml"
        self.source.parent.mkdir()
        for split in ("train", "val"):
            (self.root / "images" / split).mkdir(parents=True)
        self.config = dict(path="../images", train="train", val="val",
                           names={0: "yawning", 1: "closed_eye", 2: "open_eye"})
        self.write_config()
        self.weights = self.root / "initial.pt"
        self.weights.write_bytes(b"mock only")
        self.output = self.root / "runs" / "baseline"
        self.args = ["--data", str(self.source), "--weights", str(self.weights),
                     "--output", str(self.output)]
        self.model = Mock()

    def write_config(self):
        self.source.write_text(yaml.safe_dump(self.config), encoding="utf-8")

    def run_mock(self, *extra):
        return train(parser().parse_args(self.args + list(extra)), self.model)

    def test_original_settings_and_relative_paths(self):
        original = self.source.read_bytes()
        self.run_mock()
        self.model.assert_called_once_with(str(self.weights))
        self.model.return_value.train.assert_called_once_with(
            data=str(self.output / "local_data.yaml"), epochs=30, imgsz=640, batch=32,
            patience=10, device="0", workers=1, project=str(self.output.parent),
            name=self.output.name, exist_ok=True)
        actual = yaml.safe_load((self.output / "local_data.yaml").read_text(encoding="utf-8"))
        self.assertEqual(actual["train"], str(self.root / "images" / "train"))
        self.assertEqual(actual["val"], str(self.root / "images" / "val"))
        self.assertEqual(actual["names"], ["yawning", "closed_eye", "open_eye"])
        self.assertEqual(self.source.read_bytes(), original)

    def test_options_and_manifest(self):
        (self.root / "images" / "local.txt").write_text("./train/fake.jpg\n", encoding="utf-8")
        self.config.update(train=["train", "local.txt"], names=["closed_eye", "open_eye", "yawning"])
        self.write_config()
        self.run_mock("--epochs", "1", "--imgsz", "320", "--batch", "2", "--workers", "0",
                      "--device", "cpu", "--patience", "0")
        call = self.model.return_value.train.call_args.kwargs
        self.assertEqual([call[k] for k in ("epochs", "imgsz", "batch", "workers", "device", "patience")],
                         [1, 320, 2, 0, "cpu", 0])
        actual = yaml.safe_load(Path(call["data"]).read_text(encoding="utf-8"))
        self.assertEqual(actual["train"], [str(self.root / "images" / n) for n in ("train", "local.txt")])

    def test_rejects_existing_run(self):
        self.output.mkdir(parents=True)
        sentinel = self.output / "local_data.yaml"
        sentinel.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            self.run_mock()
        self.assertEqual(sentinel.read_bytes(), b"keep")
        self.model.assert_not_called()

    def test_rejects_bad_inputs_before_training(self):
        for update in ({"download": "something"}, {"val": "missing"}, {"train": "https://example.invalid/data"},
                       {"names": ["open_eye"] * 3}, {"nc": 2}, {"train": []}):
            with self.subTest(update=update):
                self.source.write_text(yaml.safe_dump({**self.config, **update}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.run_mock()
                self.assertFalse(self.output.exists())
        self.write_config()
        with self.assertRaises(ValueError):
            self.run_mock("--epochs", "0")
        self.weights.unlink()
        with self.assertRaises(ValueError):
            self.run_mock()
        self.assertFalse(self.output.exists())
        self.model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
