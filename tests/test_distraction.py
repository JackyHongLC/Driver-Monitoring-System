"""Synthetic fixtures for data leakage, label order and camera input regressions."""
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from src.distraction.model import CODES, LABELS, build_model, load_model, predict_frame
from training.evaluate_distraction import evaluate
from training.state_farm import balanced_subset, check_split, open_data
from training.train_distraction import classification_metrics, main


def make_fixture(root):
    rows = ["subject,classname,img"]
    for driver in range(5):
        for label in range(10):
            name = f"{driver}_{label}.jpg"
            folder = root / "imgs" / "train" / f"c{label}"
            folder.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 48), (label * 24, driver * 50, 80)).save(folder / name)
            rows.append(f"p{driver},c{label},{name}")
    (root / "driver_imgs_list.csv").write_text("\n".join(rows), encoding="utf-8")


class DistractionTest(unittest.TestCase):
    def test_quota_and_metrics(self):
        samples = [(s, c, str(n)) for s in "abc" for c in range(10) for n in range(20)]
        subset = balanced_subset(samples, 5, 58)
        self.assertEqual(subset, balanced_subset(samples, 5, 58))
        self.assertEqual(len(subset), 50)
        for c in range(10):
            self.assertEqual({s for s, y, _ in subset if y == c}, set("abc"))
        metrics = classification_metrics(torch.tensor([[3, 1], [0, 4]]))
        self.assertEqual(metrics["normal_false_alarm"], 0.25)
        self.assertAlmostEqual(metrics["macro_f1"], (6/7 + 8/9)/2)

    def test_profile_mismatch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            (root / "profile.txt").write_text("sam_dd")
            with self.assertRaises(ValueError), open_data(root):
                pass

    def test_directory_and_archives_use_same_driver_split(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            packed = root / "competition.zip"
            nested = root / "nested.zip"
            buffer = io.BytesIO()
            with ZipFile(packed, "w") as outer, ZipFile(buffer, "w") as inner:
                outer.write(root / "driver_imgs_list.csv", "driver_imgs_list.csv")
                for img in root.rglob("*.jpg"):
                    outer.write(img, img.relative_to(root))
                    inner.write(img, img.relative_to(root / "imgs"))
            with ZipFile(nested, "w") as outer:
                outer.write(root / "driver_imgs_list.csv", "driver_imgs_list.csv")
                outer.writestr("imgs.zip", buffer.getvalue())
            splits = []
            for path in (root, packed, nested):
                with open_data(path) as (train, val):
                    a, b = ({s[0] for s in part.samples} for part in (train, val))
                    self.assertFalse(a & b)
                    self.assertEqual((len(train), len(val)), (40, 10))
                    self.assertEqual(tuple(val[0][0].shape), (3, 224, 224))
                    self.assertEqual({s[1] for s in val.samples}, set(range(10)))
                    splits.append(check_split(train, val, "state_farm"))
            self.assertTrue(all(s == splits[0] for s in splits))
            self.assertEqual(splits[0]["train"]["drivers"], 4)
            self.assertEqual(splits[0]["validation"]["per_class"], dict.fromkeys(CODES, 1))

    def test_split_tracks_order_labels_and_bytes_after_sampling(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            with open_data(root, train_limit=2, val_limit=1) as (train, val):
                report = check_split(train, val, "state_farm")
                self.assertEqual(report["train"]["images"], 20)
                self.assertNotIn(".jpg", json.dumps(report))
                original = report["sha256"]
                sam = check_split(train, val, "sam_dd")
                self.assertNotEqual(sam["sha256"], original)
                self.assertEqual(sam["train"]["per_class"]["sam1"], 2)
                train.samples.reverse()
                self.assertNotEqual(check_split(train, val, "state_farm")["sha256"], original)
                train.samples.reverse()
                image = val.samples[0][2]
                Image.new("RGB", (64, 48), "white").save(image)
                self.assertNotEqual(check_split(train, val, "state_farm")["sha256"], original)
                image.write_bytes(train.samples[0][2].read_bytes())
                with self.assertRaisesRegex(ValueError, "影像內容完全相同"):
                    check_split(train, val, "state_farm")
                with self.assertRaisesRegex(ValueError, "相同駕駛人"):
                    check_split(train, train, "state_farm")

    def test_split_check_blocks_mismatch_and_survives_training(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            make_fixture(root)
            output = root / "run"
            args = ["train", "--data", str(root), "--train-per-class", "1",
                    "--epochs", "1", "--batch-size", "10", "--output", str(output)]
            with patch("sys.argv", args + ["--check-only"]), redirect_stdout(io.StringIO()) as stream:
                main()
            report = json.loads(stream.getvalue())
            self.assertEqual(len(report["sha256"]), 64)
            self.assertFalse(output.exists())
            with patch("sys.argv", args + ["--expect-split", "0" * 64]), redirect_stderr(io.StringIO()) as err:
                with patch("training.train_distraction.train") as train, self.assertRaises(SystemExit):
                    main()
                train.assert_not_called()
            self.assertIn("SHA-256", err.getvalue())
            self.assertFalse(output.exists())

            # Run one CPU epoch on synthetic images without downloading pretrained weights.
            with patch("sys.argv", args + ["--expect-split", report["sha256"]]), \
                    patch("torch.cuda.is_available", return_value=False), \
                    patch("training.train_distraction.build_model", return_value=build_model()), \
                    redirect_stdout(io.StringIO()):
                main()
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["split"], report)
            self.assertEqual(summary["epochs"], 1)
            self.assertEqual(summary["fine_tune_epochs"], 0)
            checkpoint = output / "best.pt"
            self.assertEqual(torch.load(checkpoint, weights_only=True)["split"], report)
            self.assertEqual(load_model(checkpoint).profile, "state_farm")
            result = evaluate(checkpoint, root)
            self.assertTrue(result["split_verified"])
            self.assertTrue(result["confusion_matches"])
            self.assertEqual(result["validation"]["confusion"], summary["validation"]["confusion"])
            self.assertEqual(result["validation"]["macro_f1"], summary["validation"]["macro_f1"])

    def test_duplicate_photo_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            with (root / "driver_imgs_list.csv").open("a") as f:
                f.write("\np9,c0,0_0.jpg")
            with self.assertRaises(ValueError), open_data(root):
                pass

    def test_shared_examples_match_predict_frame(self):
        path = Path(__file__).resolve().parents[1] / "docs" / "distraction-examples.json"
        examples = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual([row["class_id"] for row in examples], ["c0", "c1", None])
        frame = np.zeros((48, 64, 3), dtype=np.uint8)

        class FixedScores(torch.nn.Module):
            def __init__(self, scores):
                super().__init__()
                values = torch.tensor([scores[code] for code in CODES])
                self.logits = torch.nn.Parameter(values.log().unsqueeze(0))

            def forward(self, batch):
                return self.logits

        for row in examples:
            if not row["valid"]:
                self.assertEqual(predict_frame(None, None, row["timestamp_ms"]), row)
                continue
            model = FixedScores(row["probabilities"])
            actual = predict_frame(model, frame, row["timestamp_ms"])
            actual["confidence"] = round(actual["confidence"], 6)
            actual["probabilities"] = {k: round(v, 6) for k, v in actual["probabilities"].items()}
            self.assertEqual(actual, row)

    def test_bgr_order_and_missing_observation(self):
        class Stub(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.zeros(10))

            def forward(self, batch):
                self.rgb = batch[0, :, 0, 0]
                logits = self.bias.clone()
                logits[3] = 8
                return logits.unsqueeze(0)

        model = Stub()
        missing = predict_frame(model, None, 123)
        self.assertFalse(missing["valid"])
        self.assertIsNone(missing["class_id"])
        red = np.full((48, 64, 3), (0, 0, 255), dtype=np.uint8)
        result = predict_frame(model, red, 456)
        self.assertGreater(model.rgb[0].item(), model.rgb[2].item())
        self.assertEqual(result["class_id"], "c3")
        self.assertEqual(result["label"], "左手傳訊息")
        self.assertEqual(result["timestamp_ms"], 456)
        self.assertEqual(tuple(result["probabilities"]), CODES)
        self.assertEqual(len(LABELS), 10)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1, places=5)
