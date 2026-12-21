"""Measure single-frame distraction signals on the Tester selection split, without using Val."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from zipfile import BadZipFile

import torch
from torch.utils.data import DataLoader

from src.distraction.demo import score
from src.distraction.deployment import PROFILES
from src.warning.replay import distraction_signal
from training.evaluate_sam_dd import TESTER_SHA, WEIGHTS_SHA, verified_tester


CODES, LABELS = PROFILES["sam_dd"]


def counts():
    return dict(samples=0, unknown=0, clear=0, positive=0, exact=0, accepted_counts=dict.fromkeys(CODES, 0))


def summarize(records, min_score):
    """Separate identifying the correct action from contributing to the distraction timer."""
    if not score(min_score):
        raise ValueError("信心門檻須在 0 到 1 之間")
    classes = {code: counts() for code in CODES}
    drivers = defaultdict(counts)
    for driver, truth, prediction, confidence in records:
        if not score(confidence) or any(type(i) is not int or not 0 <= i < len(CODES) for i in (truth, prediction)):
            raise ValueError("無效的類別或信心分數")
        code = CODES[prediction]
        signal = distraction_signal(code, confidence, CODES[0], min_score)
        rows = [classes[CODES[truth]]]
        if truth == 0:
            rows.append(drivers[driver])
        for row in rows:
            row["samples"] += 1
            if signal is None:
                row["unknown"] += 1
            else:
                row["positive" if signal else "clear"] += 1
                row["exact"] += int(prediction == truth)
                row["accepted_counts"][code] += 1
    return dict(min_score=min_score, per_class=classes, normal_by_driver=list(drivers.values()))


@torch.inference_mode()
def analyze(tester, device, min_score):
    records = []
    with verified_tester(tester, device) as (model, _, validation):
        # Keep the loader in sample order. Driver IDs are used only for local grouping.
        drivers = (sample[0] for sample in validation.samples)
        for images, targets in DataLoader(validation, batch_size=64, shuffle=False):
            confidence, predicted = model(images.to(device)).softmax(dim=1).max(dim=1)
            for truth, index, value in zip(targets.tolist(), predicted.tolist(), confidence.tolist(), strict=True):
                records.append((next(drivers), truth, index, value))
    return dict(weights_sha256=WEIGHTS_SHA, tester_split_sha256=TESTER_SHA, device=device,
                torch=torch.__version__, samples=len(records), codes=CODES, labels=LABELS,
                baseline=summarize(records, 0), filtered=summarize(records, min_score))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tester", type=Path, required=True, help="Full converted Tester ZIP")
    parser.add_argument("--min-score", type=float, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--report", type=Path, required=True, help="New local JSON report")
    args = parser.parse_args()
    if not score(args.min_score):
        parser.error("信心門檻須在 0 到 1 之間")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 無法使用，請檢查環境或改用 --device cpu")
    try:
        if args.report.exists():
            raise FileExistsError("報告已存在，請使用新檔名")
        report = analyze(args.tester, args.device, args.min_score)
        text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    except (OSError, ValueError, RuntimeError, BadZipFile) as error:
        parser.error(str(error))
    print(f"Tester 選模組 {report['samples']} 張，門檻 {args.min_score}，以下均為單幀計數")
    for code, label in zip(CODES, LABELS):
        row = report["filtered"]["per_class"][code]
        print(f"{code} {label} 共 {row['samples']}，動作正確 {row['exact']}，"
              f"分心 {row['positive']}，正常 {row['clear']}，未知 {row['unknown']}")


if __name__ == "__main__":
    main()
