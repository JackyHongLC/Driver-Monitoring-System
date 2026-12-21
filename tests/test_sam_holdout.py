"""Independent SAM-DD Val selection and preprocessing using only in-memory ZIPs."""
from contextlib import redirect_stderr
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from training import evaluate_sam_dd as evaluation
from training.evaluate_sam_dd import holdout, val_samples
from training.prepare_sam_dd import thumbnail
from training.state_farm import DriverImages


NAMES = [f"RGB/Val{i}/{i % 10}/side_RGB/frame2.jpg" for i in range(1, 15)]
IGNORED = ["RGB/Tester1/1/side_RGB/frame2.jpg", "RGB/Val1/1/front_RGB/frame2.jpg",
           "RGB/Val1/1/side_RGB/frame3.png"]


class SamHoldoutTest(unittest.TestCase):
    def test_only_val_side_jpegs_in_natural_order(self):
        extra = "RGB/Val1/1/side_RGB/frame10.JPG"
        names = NAMES + [extra] + IGNORED
        expected = [(f"Val{i}", i % 10, name) for i, name in enumerate(NAMES, 1)]
        expected.insert(1, ("Val1", 1, extra))
        self.assertEqual(val_samples(names), expected)
        self.assertEqual(val_samples(names[::-1]), expected)

    def test_reject_wrong_drivers_missing_class_duplicate_and_bad_class(self):
        invalid = [
            NAMES[:-1],
            NAMES[:-1] + [NAMES[-1].replace("Val14", "Val15")],
            [name.replace("/9/", "/0/") for name in NAMES],
            NAMES + [NAMES[0]],
            NAMES + ["RGB/Val1/10/side_RGB/bad.jpg"],
            NAMES + ["RGB/Val1/x/side_RGB/bad.jpg"],
        ]
        for names in invalid:
            with self.subTest(names=names), self.assertRaises(ValueError):
                val_samples(names)

    def test_holdout_uses_training_thumbnails_and_loads_driver_images(self):
        image, source = BytesIO(), BytesIO()
        Image.new("RGB", (896, 672), "orange").save(image, "JPEG")
        with ZipFile(source, "w") as archive:
            for name in reversed(NAMES):
                archive.writestr(name, image.getvalue())
            for name in IGNORED:
                archive.writestr(name, b"not an image")
        with ZipFile(source) as archive, ZipFile(BytesIO(), "w") as scratch:
            dataset = holdout(archive, scratch)
            self.assertIsInstance(dataset, DriverImages)
            self.assertEqual(len(dataset), 14)
            expected = thumbnail(archive, ("Val1", 1, NAMES[0]))[-1]
            with dataset.open_file(0) as stream:
                self.assertEqual(stream.read(), expected)
            with dataset.open_file(0) as stream, Image.open(stream) as resized:
                self.assertEqual((resized.format, resized.size), ("JPEG", (448, 336)))
            tensor, target = dataset[0]
            self.assertEqual((tuple(tensor.shape), target), ((3, 224, 224), 1))

    def test_wrong_weights_fail_before_loading_or_opening_data(self):
        with patch.object(evaluation, "WEIGHTS") as path, patch.object(evaluation.torch, "load") as load:
            path.read_bytes.return_value = b"another model"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                evaluation.evaluate(None, None, "cpu")
            load.assert_not_called()

    def test_existing_report_prevents_evaluation(self):
        with TemporaryDirectory() as tmp, patch.object(evaluation, "evaluate") as evaluate:
            report = Path(tmp) / "val.json"
            report.write_bytes(b"previous")
            args = ["evaluate", "--report", str(report), "--data", "rgb.zip", "--tester", "tester.zip"]
            with patch("sys.argv", args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                evaluation.main()
            evaluate.assert_not_called()
            self.assertEqual(report.read_bytes(), b"previous")
