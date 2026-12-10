"""Exercise SAM-DD sampling and output protection without real driver images."""
from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from PIL import Image

from training.prepare_sam_dd import prepare, select


def synthetic_names():
    return [f"RGB/Tester{driver:02d}/{label}/side_RGB/frame{frame}.jpg"
            for driver in range(28) for label in range(10) for frame in range(12)]


class SamPreparationTest(unittest.TestCase):
    def test_archive_order_only_matters_in_legacy_mode(self):
        names = synthetic_names()
        selected = list(select(names))
        self.assertEqual(selected, list(select(names[::-1])))
        self.assertEqual(selected, list(select(names, archive_order=True)))
        self.assertNotEqual(selected, list(select(names[::-1], archive_order=True)))

    def test_ambiguous_or_incomplete_group_is_rejected(self):
        names = synthetic_names()
        for invalid in (names + [names[0]], names[11:]):
            with self.assertRaises(ValueError):
                list(select(invalid))

    def test_driver_isolation_and_class_quotas(self):
        selected = list(select(synthetic_names()))
        train, validation = selected[:2000], selected[2000:]
        training_drivers = {s for s, _, _ in train}
        validation_drivers = {s for s, _, _ in validation}
        self.assertEqual((len(training_drivers), len(validation_drivers)), (22, 6))
        self.assertTrue(training_drivers.isdisjoint(validation_drivers))
        for rows, quota in ((train, 200), (validation, 50)):
            self.assertEqual(Counter(c for _, c, _ in rows), dict.fromkeys(range(10), quota))
        self.assertEqual(len({name for _, _, name in selected}), 2500)

    def test_decode_failure_leaves_no_partial_archive_or_overwrite(self):
        names = synthetic_names()
        first = next(iter(select(names)))[2]
        image = BytesIO()
        Image.new("RGB", (8, 8)).save(image, "JPEG")
        with TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "source.zip", Path(tmp) / "sample.zip"
            with ZipFile(source, "x") as archive:
                for name in names:
                    archive.writestr(name, image.getvalue() if name == first else b"broken")
            with self.assertRaises((OSError, ValueError)):
                prepare(source, target)
            self.assertFalse(target.exists())
            target.write_bytes(b"old sample")
            with self.assertRaises(FileExistsError):
                prepare(source, target)
            self.assertEqual(target.read_bytes(), b"old sample")
