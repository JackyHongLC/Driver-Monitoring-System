"""Portable ONNX metadata and transfer checks. Uses only the standard library."""
import argparse
import hashlib
import json
from pathlib import Path
import re


LABELS = (
    "正常駕駛", "右手傳訊息", "右手講電話", "左手傳訊息", "左手講電話",
    "操作音響", "喝飲料", "伸手到後座", "整理頭髮或化妝", "與乘客交談",
)
CODES = tuple(f"c{i}" for i in range(len(LABELS)))
PROFILES = {
    "state_farm": (CODES, LABELS),
    "sam_dd": (
        tuple(f"sam{i}" for i in range(10)),
        ("正常駕駛", "喝水", "左手講電話", "右手講電話", "左手傳訊息",
         "右手傳訊息", "整理頭髮", "調整眼鏡", "伸手到後座", "低頭"),
    ),
}
SIZE = (224, 224)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
OPSET = 17
LOGIT_TOLERANCE = 1e-4


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_path(model):
    return model.with_suffix(model.suffix + ".json")


def manifest(model, profile):
    return model_spec(sha256(model), profile)


def model_spec(onnx_sha256, profile):
    codes, labels = PROFILES[profile]
    return {
        "schema": 1, "onnx_sha256": onnx_sha256, "opset": OPSET,
        "profile": profile, "codes": list(codes), "labels": list(labels),
        "input": {"name": "image", "shape": [1, 3, *SIZE], "dtype": "float32",
                  "layout": "NCHW", "color": "RGB", "resize": "full_frame_bilinear_antialias",
                  "divide_by": 255, "mean": list(MEAN), "std": list(STD)},
        "output": {"name": "logits", "shape": [1, len(codes)], "dtype": "float32",
                   "probabilities": "softmax(axis=1)"},
    }


def verify(model, expected_profile=None):
    data = json.loads(manifest_path(model).read_text(encoding="utf-8"))
    profile = data.get("profile") if isinstance(data, dict) else None
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError("模型清單缺少可辨識的 profile")
    if expected_profile is not None and profile != expected_profile:
        raise ValueError(f"需要 {expected_profile}，收到 {profile}")
    expected = manifest(model, profile)
    if data.get("onnx_sha256") != expected["onnx_sha256"]:
        raise ValueError("ONNX SHA-256 不符，請重新核對模型和清單")
    if data != expected:
        raise ValueError("類別順序、前處理或模型規格與此版本不符")
    return data


def verify_engine(engine, payload=None):
    """Check the build receipt against the engine bytes and this project's static model spec."""
    receipt = json.loads(manifest_path(engine).read_text(encoding="utf-8"))
    spec = receipt.get("source") if isinstance(receipt, dict) else None
    if not isinstance(spec, dict):
        raise ValueError("引擎清單缺少來源模型規格")
    profile, digest = spec.get("profile"), spec.get("onnx_sha256")
    if (not isinstance(profile, str) or profile not in PROFILES
            or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
            or spec != model_spec(digest, profile)):
        raise ValueError("引擎清單的來源、類別順序或前處理與此版本不符")
    if payload is None:
        actual = sha256(engine) if engine.stat().st_size else None
    else:
        actual = hashlib.sha256(payload).hexdigest() if payload else None
    if not actual or actual != receipt.get("engine_sha256"):
        raise ValueError("引擎檔案為空或 SHA-256 不符")
    return receipt


def main():
    parser = argparse.ArgumentParser(description="核對 ONNX 檔案雜湊及部署清單")
    parser.add_argument("model", type=Path)
    parser.add_argument("--profile", choices=PROFILES, help="要求指定的類別表")
    args = parser.parse_args()
    try:
        data = verify(args.model, args.profile)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
