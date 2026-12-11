"""Identify the project's two reference checkpoints by SHA-256 without loading them."""
import argparse
import json
from pathlib import Path

from .distraction.deployment import sha256


# feature/distraction 7a213d8 and feature/fatigue ddbda15. Filenames may change on transfer.
SAM_DD_SHA = "255c62b6a791eb20feee79e08cbaf5177d0393f94c6b776e866c0a9b6b071d50"
KNOWN = {
    SAM_DD_SHA: ("distraction", "MobileNetV3-Small"),
    "6bfd912a63f022aa89f02d0da20c85e05955ed497bb8e2e8a41a2533687020a1": ("fatigue", "YOLOv8n"),
}


def check_weights(*, fatigue=None, distraction=None, require_known=True):
    """Require reference bytes for transfer checks, but allow custom models at inference."""
    if fatigue is None and distraction is None:
        raise ValueError("請指定 --fatigue 或 --distraction，亦可同時核對兩份權重")
    checked = {}
    for role, path in (("fatigue", fatigue), ("distraction", distraction)):
        if path is None:
            continue
        if not path.is_file():
            raise ValueError(f"--{role} 找不到本機檔案：{path.name}")
        digest = sha256(path)
        if any(entry["sha256"] == digest for entry in checked.values()):
            raise ValueError("正面和側面權重的檔案內容相同，請分別指定眼嘴與分心模型")
        actual, model = KNOWN.get(digest, (None, None))
        if actual is not None and actual != role:
            raise ValueError(f"--{role} 收到 {model}，請將 {path.name} 用於 --{actual}")
        if require_known and actual is None:
            raise ValueError(f"--{role} 的 SHA-256 與兩份參考權重皆不符，請確認版本或檔案是否完整：{digest}")
        checked[role] = dict(model=model, sha256=digest)
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fatigue", type=Path, help="Front-view YOLOv8n .pt")
    parser.add_argument("--distraction", type=Path, help="Side-view SAM-DD MobileNetV3-Small .pt")
    args = parser.parse_args()
    try:
        result = check_weights(fatigue=args.fatigue, distraction=args.distraction)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
