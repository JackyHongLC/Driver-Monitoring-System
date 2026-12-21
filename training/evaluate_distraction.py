"""Re-evaluate best.pt on its original validation split without training or downloading weights."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from pickle import UnpicklingError
from zipfile import BadZipFile

import torch
import torchvision
from torch.utils.data import DataLoader

from src.distraction.model import model_from_checkpoint
from training.state_farm import DEFAULT_DATA, check_split, open_data
from training.train_distraction import run_epoch


def check_reference(checkpoint, train, validation, split, codes):
    if "split" in checkpoint and checkpoint["split"] != split:
        raise ValueError("資料分割與權重紀錄不符，請核對資料版本和抽樣順序")
    drivers = sorted({subject for subject, _, _ in validation.samples})
    if (drivers != checkpoint["validation_subjects"]
            or checkpoint.get("train_size", len(train)) != len(train)
            or checkpoint.get("validation_size", len(validation)) != len(validation)):
        raise ValueError("驗證駕駛人或樣本數與權重紀錄不符")

    matrix = checkpoint["validation"]["confusion"]
    counts = split["validation"]["per_class"]
    if not isinstance(matrix, list) or len(matrix) != len(codes):
        raise ValueError("原驗證混淆矩陣大小錯誤")
    for code, row in zip(codes, matrix):
        if (not isinstance(row, list) or len(row) != len(codes)
                or any(type(n) is not int or n < 0 for n in row) or sum(row) != counts[code]):
            raise ValueError(f"原驗證混淆矩陣或 {code} 樣本數不符")
    return matrix


def evaluate(path, data):
    raw = path.read_bytes()
    checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("請使用本專案訓練產生的 best.pt")
    model = model_from_checkpoint(checkpoint)
    seed, batch_size = checkpoint["seed"], checkpoint["batch_size"]
    # Early State Farm checkpoints predate sampling limits and used the full split.
    train_limit = checkpoint.get("train_limit")
    val_limit = checkpoint.get("val_limit")
    with open_data(data, seed, train_limit, val_limit, model.profile) as (train, validation):
        split = check_split(train, validation, model.profile)
        original = check_reference(checkpoint, train, validation, split, model.codes)
        measured = run_epoch(model, DataLoader(validation, batch_size=batch_size), "cpu")

    return {
        "checkpoint_sha256": hashlib.sha256(raw).hexdigest(),
        "device": "cpu", "torch": torch.__version__, "torchvision": torchvision.__version__,
        "seed": seed, "batch_size": batch_size, "train_limit": train_limit, "val_limit": val_limit,
        "codes": model.codes, "labels": model.labels, "split": split,
        "split_verified": "split" in checkpoint,
        "original_confusion": original, "validation": measured,
        "confusion_matches": measured["confusion"] == original,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Trusted best.pt from this project")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Original directory or ZIP")
    parser.add_argument("--report", type=Path, required=True, help="New local JSON report")
    args = parser.parse_args()
    try:
        if args.report.exists():
            raise FileExistsError(f"報告已存在，請換檔名 {args.report}")
        report = evaluate(args.checkpoint, args.data)
        text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, BadZipFile, EOFError, UnpicklingError) as error:
        parser.error(str(error))

    metrics = report["validation"]
    print(f"驗證 {report['split']['validation']['images']} 張，準確率 {metrics['accuracy']:.2%}，"
          f"macro F1 {metrics['macro_f1']:.4f}，正常駕駛單幀誤報率 {metrics['normal_false_alarm']:.2%}")
    for code, label, recall in zip(report["codes"], report["labels"], metrics["recall"]):
        print(f"{code} {label} 召回率 {recall:.2%}")
    print("分割雜湊一致" if report["split_verified"] else "舊權重缺少分割雜湊，無法確認原始樣本完全一致")
    print("混淆矩陣一致" if report["confusion_matches"] else "混淆矩陣不同，請比對報告")
    return 0 if report["split_verified"] and report["confusion_matches"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
