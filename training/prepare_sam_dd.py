"""Prepare a small, driver-disjoint side-view benchmark from a local SAM-DD RGB ZIP."""
import argparse
from collections import defaultdict
from io import BytesIO
from pathlib import Path
import random
from zipfile import ZipFile

from PIL import Image


def select(names, seed=58):
    groups = defaultdict(list)
    for name in names:
        parts = name.split("/")
        if len(parts) != 5 or not name.lower().endswith(".jpg"):
            continue
        _, subject, number, view, _ = parts
        if subject.startswith("Tester") and view == "side_RGB":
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
                start = rng.randint(0, len(files) - count)
                for name in files[start:start + count]:
                    yield subject, cls, name


def prepare(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = ["subject,classname,img"]
    with ZipFile(source) as archive, ZipFile(target, "x") as output:
        for subject, cls, name in select(archive.namelist()):
            filename = f"{subject}_{cls}_{Path(name).name}"
            with Image.open(archive.open(name)) as raw:
                image = raw.convert("RGB")
            image.thumbnail((448, 336))
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=94)
            output.writestr(f"imgs/train/c{cls}/{filename}", buffer.getvalue())
            rows.append(f"{subject},c{cls},{filename}")
        output.writestr("driver_imgs_list.csv", "\n".join(rows))
        output.writestr("profile.txt", "sam_dd")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.target)
