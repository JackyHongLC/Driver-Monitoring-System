"""Prepare a small, driver-disjoint side-view benchmark from a local SAM-DD RGB ZIP."""
import argparse
from collections import defaultdict
import csv
from io import BytesIO, StringIO
from pathlib import Path
import random
import re
from zipfile import BadZipFile, ZipFile

from PIL import Image


def frame_key(name):
    """Keep frame2 before frame10, with the full path breaking ties like 2 vs 02."""
    parts = re.split(r"([0-9]+)", name)
    return tuple(int(part) if i % 2 else part for i, part in enumerate(parts)), name


def select(names, seed=58, *, archive_order=False):
    groups = defaultdict(list)
    for name in names:
        parts = name.split("/")
        if len(parts) != 5 or not name.lower().endswith(".jpg"):
            continue
        _, subject, number, view, _ = parts
        if subject.startswith("Tester") and view == "side_RGB":
            if not number.isdecimal() or not 0 <= int(number) < 10:
                raise ValueError(f"無法辨認 SAM-DD 動作編號：{number}")
            groups[subject, int(number)].append(name)
    subjects = sorted({s for s, _ in groups})
    if len(subjects) != 28:
        raise ValueError("Expected 28 Tester identities from the SAM-DD RGB archive")
    random.Random(seed).shuffle(subjects)
    rng = random.Random(seed)
    for drivers, limit in [(subjects[6:], 200), (subjects[:6], 50)]:
        for cls in range(10):
            eligible = [s for s in drivers if (s, cls) in groups]
            rng.shuffle(eligible)
            if not eligible:
                raise ValueError(f"Missing class {cls}")
            quota, remainder = divmod(limit, len(eligible))
            for j, subject in enumerate(eligible):
                files = groups[subject, cls]
                count = quota + (j < remainder)
                if len(files) < count:
                    raise ValueError(f"{subject} 的動作 {cls} 需要 {count} 張，只有 {len(files)} 張")
                if len(set(files)) != len(files):
                    raise ValueError(f"{subject} 的動作 {cls} 有重複影格路徑")
                if not archive_order:
                    files.sort(key=frame_key)
                start = rng.randint(0, len(files) - count)
                for name in files[start:start + count]:
                    yield subject, cls, name


def prepare(source, target, *, archive_order=False):
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = StringIO()
    writer = csv.writer(rows, lineterminator="\n")
    writer.writerow(["subject", "classname", "img"])
    with ZipFile(source) as archive:
        chosen = list(select(archive.namelist(), archive_order=archive_order))
        output = ZipFile(target, "x")
        try:
            with output:
                for subject, cls, name in chosen:
                    filename = f"{subject}_{cls}_{Path(name).name}"
                    with archive.open(name) as stream, Image.open(stream) as raw:
                        image = raw.convert("RGB")
                    image.thumbnail((448, 336))
                    buffer = BytesIO()
                    image.save(buffer, format="JPEG", quality=94)
                    output.writestr(f"imgs/train/c{cls}/{filename}", buffer.getvalue())
                    writer.writerow([subject, f"c{cls}", filename])
                output.writestr("driver_imgs_list.csv", rows.getvalue())
                output.writestr("profile.txt", "sam_dd")
        except BaseException:
            # The exclusive open above guarantees this call created the incomplete ZIP.
            target.unlink(missing_ok=True)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--archive-order", action="store_true",
                        help="Reproduce older experiments using the original ZIP entry order")
    args = parser.parse_args()
    try:
        prepare(args.source, args.target, archive_order=args.archive_order)
    except (OSError, ValueError, BadZipFile) as error:
        parser.error(str(error))
