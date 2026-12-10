"""Exercise SAM-DD sampling and output protection without real driver images."""
from collections import Counter
import csv
from io import BytesIO, StringIO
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
    def test_full_keeps_every_side_frame_in_natural_order_without_quotas(self):
        names = synthetic_names() + ["RGB/Tester00/0/side_RGB/frame20.JPG"]
        ignored = ["RGB/Val01/0/side_RGB/frame1.jpg", "RGB/Tester00/0/front_RGB/frame1.jpg",
                   "RGB/Tester00/0/side_RGB/frame1.png"]
        selected = list(select(names[::-1] + ignored, full=True))
        self.assertCountEqual([name for _, _, name in selected], names)
        self.assertEqual([name for s, c, name in selected if (s, c) == ("Tester00", 0)],
                         names[:12] + names[-1:])
        with self.assertRaises(ValueError):
            list(select(names + [names[0]], full=True))
        with self.assertRaises(ValueError):
            list(select(names, full=True, archive_order=True))

    def test_full_archive_and_csv_include_even_small_groups(self):
        names = synthetic_names()[::12]  # One frame per driver and class.
        image = BytesIO()
        Image.new("RGB", (8, 8)).save(image, "JPEG")
        with TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "source.zip", Path(tmp) / "full.zip"
            with ZipFile(source, "x") as archive:
                for name in names:
                    archive.writestr(name, image.getvalue())
                archive.writestr("RGB/Val01/0/side_RGB/ignored.jpg", b"not an image")
                archive.writestr("RGB/Tester00/0/front_RGB/ignored.jpg", b"not an image")
            with self.assertRaises(ValueError):
                prepare(source, target, full=True, archive_order=True)
            self.assertFalse(target.exists())
            prepare(source, target, full=True)
            with ZipFile(target) as archive:
                rows = list(csv.DictReader(StringIO(archive.read("driver_imgs_list.csv").decode())))
                self.assertEqual(archive.read("profile.txt"), b"sam_dd")
                self.assertCountEqual([(r["subject"], r["classname"]) for r in rows],
                                      [(f"Tester{d:02d}", f"c{c}") for d in range(28) for c in range(10)])
                self.assertCountEqual([name for name in archive.namelist() if name.endswith(".jpg")],
                                      [f"imgs/train/{r['classname']}/{r['img']}" for r in rows])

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
