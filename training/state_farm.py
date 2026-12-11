"""State Farm CSV + train images, from directories or a Kaggle ZIP."""
import csv
import hashlib
import io
import json
import random
import shutil
import tempfile
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
from torch.utils.data import Dataset

from src.distraction.model import CODES, PREPROCESS, PROFILES

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "datasets" / "State_Farm"
CSV_NAME = "driver_imgs_list.csv"


class DriverImages(Dataset):
    def __init__(self, samples, archive):
        self.samples = samples
        self.archive = archive

    def __len__(self):
        return len(self.samples)

    def open_file(self, index):
        path = self.samples[index][2]
        return self.archive.open(path) if self.archive else path.open("rb")

    def __getitem__(self, index):
        target = self.samples[index][1]
        with self.open_file(index) as source, Image.open(source) as image:
            return PREPROCESS(image.convert("RGB")), target


def check_split(train, validation, profile):
    """Identify the selected examples in loader order, independent of ZIP layout."""
    codes, labels = PROFILES[profile]
    digest = hashlib.sha256()

    def include(fields):
        line = json.dumps(fields, ensure_ascii=True, separators=(",", ":"))
        digest.update((line + "\n").encode("ascii"))

    include([1, profile, codes, labels])
    report = {"version": 1, "profile": profile}
    train_drivers = {s[0] for s in train.samples}
    if any(s[0] in train_drivers for s in validation.samples):
        raise ValueError("訓練與驗證有相同駕駛人，請檢查分組。")
    train_images = set()
    for name, dataset in (("train", train), ("validation", validation)):
        counts = dict.fromkeys(codes, 0)
        for index, (subject, target, path) in enumerate(dataset.samples):
            with dataset.open_file(index) as source:
                image_hash = hashlib.sha256(source.read()).hexdigest()
            if name == "train":
                train_images.add(image_hash)
            elif image_hash in train_images:
                raise ValueError(f"驗證第 {index + 1} 張與訓練影像內容完全相同，請檢查資料來源。")
            counts[codes[target]] += 1
            include([name, subject, codes[target], Path(path).name, image_hash])
        report[name] = {"drivers": len({s[0] for s in dataset.samples}),
                        "images": len(dataset), "per_class": counts}
    report["sha256"] = digest.hexdigest()
    return report


def read_rows(stream):
    rows = list(csv.DictReader(stream))
    if not rows or not {"subject", "classname", "img"}.issubset(rows[0]):
        raise ValueError("CSV 必須含 subject、classname、img 欄位及資料列。")
    seen = set()
    for row in rows:
        name = row["img"]
        if not name or Path(name).name != name or not name.lower().endswith((".jpg", ".jpeg", ".png")):
            raise ValueError(f"影像檔名錯誤：{name}")
        if name in seen or row["classname"] not in CODES or not (row["subject"] or "").strip():
            raise ValueError(f"重複影像、類別或駕駛人欄位錯誤：{name}")
        row["subject"] = row["subject"].strip()
        seen.add(name)
    return rows


def split_by_driver(samples, seed):
    drivers = sorted({s[0] for s in samples})
    if len(drivers) < 2:
        raise ValueError("至少需要兩位不同駕駛，才能分開訓練與驗證。")
    random.Random(seed).shuffle(drivers)
    held_out = set(drivers[:max(1, round(len(drivers) * 0.2))])
    train, val = [], []
    for sample in samples:
        (val if sample[0] in held_out else train).append(sample)
    for title, group in [("train", train), ("validation", val)]:
        counts = [0] * len(CODES)
        for _, target, _ in group:
            counts[target] += 1
        if 0 in counts:
            raise ValueError(f"{title} 缺少類別，請檢查資料完整性或更換 --seed。")
    return train, val


def balanced_subset(samples, limit, seed):
    """Draw round-robin across drivers within each class, after splitting."""
    if limit is None:
        return samples
    if limit < 1:
        raise ValueError("每類取樣上限須為正數。")
    rng = random.Random(seed)
    selected = []
    for target in range(len(CODES)):
        groups = defaultdict(list)
        for sample in samples:
            if sample[1] == target:
                groups[sample[0]].append(sample)
        pools = [groups[key] for key in sorted(groups)]
        rng.shuffle(pools)
        for pool in pools:
            rng.shuffle(pool)
        count = 0
        while pools and count < limit:
            for pool in pools:
                selected.append(pool.pop())
                count += 1
                if count == limit:
                    break
            pools = [pool for pool in pools if pool]
    return selected


@contextmanager
def open_data(path, seed=58, train_limit=None, val_limit=None, profile="state_farm"):
    """Keep ZIP handles alive for both loaders, using a single reader process."""
    path = Path(path)
    with ExitStack() as stack:
        archive = None
        if path.is_dir() and not (path / CSV_NAME).is_file():
            zips = list(path.glob("*.zip"))
            if len(zips) != 1:
                raise FileNotFoundError(f"請在 {path} 放入一個官方 ZIP，或用 --data 指定 ZIP 或 CSV 所在目錄。")
            path = zips[0]

        if path.is_file():
            archive = stack.enter_context(ZipFile(path))
            metadata = [n for n in archive.namelist() if n.split("/")[-1] == CSV_NAME]
            if len(metadata) != 1:
                raise ValueError("ZIP 中需有一份 driver_imgs_list.csv。")
            with io.TextIOWrapper(archive.open(metadata[0]), encoding="utf-8-sig") as stream:
                rows = read_rows(stream)
            prefix = metadata[0][:-len(CSV_NAME)]
            marker = prefix + "profile.txt"
            detected = archive.read(marker).decode().strip() if marker in archive.namelist() else "state_farm"
            if prefix + "imgs.zip" in archive.namelist():
                nested = stack.enter_context(tempfile.TemporaryFile())
                with archive.open(prefix + "imgs.zip") as source:
                    shutil.copyfileobj(source, nested)
                archive = stack.enter_context(ZipFile(nested))
                prefix = ""
        else:
            marker = path / "profile.txt"
            detected = marker.read_text(encoding="utf-8").strip() if marker.is_file() else "state_farm"
            with (path / CSV_NAME).open(encoding="utf-8-sig", newline="") as stream:
                rows = read_rows(stream)
            if (path / "imgs.zip").is_file():
                archive = stack.enter_context(ZipFile(path / "imgs.zip"))
            prefix = ""

        if detected != profile:
            raise ValueError(f"資料集類別不符：{detected}，目前指定 {profile}。請確認 --profile。")
        if archive:
            files = set(archive.namelist())
            root = prefix + "imgs/train/" if any(n.startswith(prefix + "imgs/train/") for n in files) else prefix + "train/"
        else:
            root = path / "imgs" / "train"
            if not root.is_dir():
                root = path / "train"
        samples = []
        for row in rows:
            code = row["classname"]
            relative = f"{code}/{row['img']}"
            if archive:
                name = root + relative
                exists = name in files
            else:
                name = root / relative
                exists = name.is_file()
            if not exists:
                raise FileNotFoundError(f"找不到 CSV 指定的訓練照片：{name}")
            samples.append((row["subject"], CODES.index(code), name))
        train, val = split_by_driver(samples, seed)
        train = balanced_subset(train, train_limit, seed)
        val = balanced_subset(val, val_limit, seed)
        yield DriverImages(train, archive), DriverImages(val, archive)
