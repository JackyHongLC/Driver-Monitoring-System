"""Prepare a small benchmark or all Tester side views from a local SAM-DD RGB ZIP."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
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


def side_groups(names, prefix):
    groups = defaultdict(list)
    for name in names:
        parts = name.split("/")
        if len(parts) != 5 or not name.lower().endswith(".jpg"):
            continue
        _, subject, number, view, _ = parts
        if subject.startswith(prefix) and view == "side_RGB":
            if not number.isdecimal() or not 0 <= int(number) < 10:
                raise ValueError(f"無法辨認 SAM-DD 動作編號：{number}")
            groups[subject, int(number)].append(name)
    return groups


def select(names, seed=58, *, archive_order=False, full=False):
    if full and archive_order:
        raise ValueError("Archive order is only for reproducing the small benchmark")
    groups = side_groups(names, "Tester")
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
                count = len(files) if full else quota + (j < remainder)
                if len(files) < count:
                    raise ValueError(f"{subject} 的動作 {cls} 需要 {count} 張，只有 {len(files)} 張")
                if len(set(files)) != len(files):
                    raise ValueError(f"{subject} 的動作 {cls} 有重複影格路徑")
                if not archive_order:
                    files.sort(key=frame_key)
                start = 0 if full else rng.randint(0, len(files) - count)
                for name in files[start:start + count]:
                    yield subject, cls, name


def thumbnail(archive, sample):
    subject, cls, name = sample
    filename = f"{subject}_{cls}_{Path(name).name}"
    with archive.open(name) as stream, Image.open(stream) as raw:
        image = raw.convert("RGB")
    image.thumbnail((448, 336))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=94)
    return subject, cls, filename, buffer.getvalue()


def thumbnails(archive, chosen, *, workers=6):
    """Bound queued images and keep output order independent of worker timing."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(chosen), 128):
            batch = chosen[start:start + 128]
            yield from pool.map(lambda item: thumbnail(archive, item), batch)
            if workers > 1 and (start % 1024 == 0 or start + len(batch) == len(chosen)):
                print(f"Prepared {start + len(batch)}/{len(chosen)}", flush=True)


def prepare(source, target, *, archive_order=False, full=False):
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = StringIO()
    writer = csv.writer(rows, lineterminator="\n")
    writer.writerow(["subject", "classname", "img"])
    with ZipFile(source) as archive:
        chosen = list(select(archive.namelist(), archive_order=archive_order, full=full))
        output = ZipFile(target, "x")
        try:
            with output:
                for subject, cls, filename, data in thumbnails(archive, chosen, workers=6 if full else 1):
                    output.writestr(f"imgs/train/c{cls}/{filename}", data)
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
    parser.add_argument("--full", action="store_true", help="Use every Tester side_RGB frame, leaving Val untouched")
    parser.add_argument("--archive-order", action="store_true",
                        help="Reproduce older experiments using the original ZIP entry order")
    args = parser.parse_args()
    try:
        prepare(args.source, args.target, archive_order=args.archive_order, full=args.full)
    except (OSError, ValueError, BadZipFile) as error:
        parser.error(str(error))
