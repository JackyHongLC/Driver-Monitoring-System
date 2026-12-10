"""Evaluate the released SAM-DD classifier once on all held-out Val side views."""
import argparse
from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryFile
from zipfile import BadZipFile, ZipFile

import torch
import torchvision
from torch.utils.data import DataLoader

from src.distraction.model import PROFILES, model_from_checkpoint
from training.prepare_sam_dd import frame_key, side_groups, thumbnails
from training.state_farm import DriverImages, check_split, open_data
from training.train_distraction import run_epoch


WEIGHTS = Path("weights/distraction-sam-dd-20261211.pt")
WEIGHTS_SHA = "255c62b6a791eb20feee79e08cbaf5177d0393f94c6b776e866c0a9b6b071d50"
TESTER_SHA = "e7904b3fbf0defa329100885c1181b079024a81b1b5a8f054badca454357db23"


def val_samples(names):
    groups = side_groups(names, "Val")
    if {s for s, _ in groups} != {f"Val{i}" for i in range(1, 15)}:
        raise ValueError("需要完整的 14 組 Val 側拍影像")
    if {c for _, c in groups} != set(range(len(PROFILES["sam_dd"][0]))):
        raise ValueError("Val 側拍影像未涵蓋全部類別")
    samples = []
    for subject, cls in sorted(groups, key=lambda key: (frame_key(key[0]), key[1])):
        files = groups[subject, cls]
        if len(files) != len(set(files)):
            raise ValueError("Val 有重複影格路徑")
        samples.extend((subject, cls, name) for name in sorted(files, key=frame_key))
    return samples


def holdout(archive, scratch):
    """Reuse the training conversion without creating another trainable archive."""
    samples = []
    seen = set()
    for subject, cls, name, data in thumbnails(archive, val_samples(archive.namelist())):
        if name in seen:
            raise ValueError("Val 轉換後的檔名重複")
        seen.add(name)
        scratch.writestr(name, data)
        samples.append((subject, cls, name))
    return DriverImages(samples, scratch)


@contextmanager
def verified_tester(tester, device):
    """Open only the released classifier and its original train and selection splits."""
    raw = WEIGHTS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != WEIGHTS_SHA:
        raise ValueError("已發布的側拍權重 SHA-256 不符")
    model = model_from_checkpoint(torch.load(BytesIO(raw), map_location="cpu", weights_only=True), device)
    with open_data(tester, seed=58, profile="sam_dd") as (train, validation):
        if check_split(train, validation, "sam_dd")["sha256"] != TESTER_SHA:
            raise ValueError("Tester 分割不符，請使用訓練時的完整轉換檔")
        yield model, train, validation


def evaluate(data, tester, device):
    with verified_tester(tester, device) as (model, train, validation):
        # Exclude both training and checkpoint-selection images from the final evaluation.
        reference = DriverImages(train.samples + validation.samples, train.archive)
        with ZipFile(data) as archive, TemporaryFile() as tmp, ZipFile(tmp, "w") as scratch:
            val = holdout(archive, scratch)
            if len(val) != 14336:
                raise ValueError("Val 側拍張數不符，請核對 RGB 原始檔")
            audit = check_split(reference, val, "sam_dd")
            metrics = run_epoch(model, DataLoader(val, batch_size=64), device)
    return dict(weights_sha256=WEIGHTS_SHA, tester_split_sha256=TESTER_SHA,
                tester_val_sha256=audit["sha256"], tester=audit["train"], val=audit["validation"],
                profile=model.profile, codes=model.codes, labels=model.labels, metrics=metrics,
                device=device, torch=torch.__version__, torchvision=torchvision.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Original SAM-DD RGB ZIP")
    parser.add_argument("--tester", type=Path, required=True, help="Full converted Tester ZIP")
    parser.add_argument("--report", type=Path, required=True, help="New local JSON report")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    try:
        if args.report.exists():
            raise FileExistsError("報告已存在，請使用新檔名")
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA 無法使用，請檢查環境或改用 --device cpu")
        report = evaluate(args.data, args.tester, args.device)
        text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    except (OSError, ValueError, RuntimeError, BadZipFile, FloatingPointError) as error:
        parser.error(str(error))
    metrics = report["metrics"]
    print(f"Val {report['val']['images']} 張，準確率 {metrics['accuracy']:.2%}，"
          f"macro F1 {metrics['macro_f1']:.4f}，正常單幀誤報率 {metrics['normal_false_alarm']:.2%}")
    for code, label, recall in zip(report["codes"], report["labels"], metrics["recall"]):
        print(f"{code} {label} 召回率 {recall:.2%}")


if __name__ == "__main__":
    main()
