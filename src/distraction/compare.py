"""Compare a checkpoint and its ONNX export on the same local images."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from .deployment import LOGIT_TOLERANCE, sha256, verify
from .model import PREPROCESS, load_model


def compare_logits(reference, exported, codes):
    for values in (reference, exported):
        if values.shape != (1, len(codes)) or values.dtype != np.float32:
            raise ValueError("模型輸出的形狀或型別不符")
        if not np.isfinite(values).all():
            raise ValueError("模型分數含 NaN 或無限值")
    a, b = reference[0], exported[0]
    pa, pb = (torch.from_numpy(x).softmax(0).numpy() for x in (a, b))
    return {
        "torch_class": codes[a.argmax()], "onnx_class": codes[b.argmax()],
        "torch_logits": a.tolist(), "onnx_logits": b.tolist(),
        "max_logit_diff": float(np.max(np.abs(a.astype(float) - b))),
        "max_probability_diff": float(np.max(np.abs(pa - pb))),
        "within_tolerance": bool(np.allclose(b, a, rtol=LOGIT_TOLERANCE, atol=LOGIT_TOLERANCE)),
    }


@torch.inference_mode()
def compare(checkpoint, onnx_path, images, bundle=None):
    paths = sorted((p for p in images.rglob("*") if p.is_file()
                    and p.suffix.lower() in {".jpg", ".jpeg", ".png"}), key=lambda p: p.as_posix())
    if not paths:
        raise ValueError("找不到 JPG、JPEG 或 PNG 測試影像")
    model = load_model(checkpoint)
    spec = verify(onnx_path, model.profile)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    if session.get_modelmeta().custom_metadata_map.get("distraction.profile") != model.profile:
        raise ValueError("ONNX 內嵌的類別表與權重不符，請核對或重新匯出")

    if bundle is not None:
        bundle.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in paths:
        raw = path.read_bytes()
        try:
            with Image.open(io.BytesIO(raw)) as image:
                sample = PREPROCESS(image.convert("RGB")).unsqueeze(0)
        except (OSError, ValueError) as error:
            raise ValueError(f"影像無法解碼：{path}") from error
        tensor = sample.numpy()
        reference = model(sample).numpy()
        exported = session.run([spec["output"]["name"]], {spec["input"]["name"]: tensor})[0]
        row = compare_logits(reference, exported, model.codes)
        payload = tensor.astype("<f4", copy=False).tobytes()
        if bundle is not None:
            (bundle / f"{len(rows):06d}.f32").write_bytes(payload)
        rows.append({"image_sha256": hashlib.sha256(raw).hexdigest(),
                     "input_sha256": hashlib.sha256(payload).hexdigest(),
                     **row})

    matches = sum(r["torch_class"] == r["onnx_class"] for r in rows)
    return {
        "passed": matches == len(rows) and all(r["within_tolerance"] for r in rows),
        "count": len(rows), "top1_matches": matches,
        "max_logit_diff": max(r["max_logit_diff"] for r in rows),
        "max_probability_diff": max(r["max_probability_diff"] for r in rows),
        "rtol": LOGIT_TOLERANCE, "atol": LOGIT_TOLERANCE,
        "profile": model.profile, "codes": list(model.codes),
        "checkpoint_sha256": sha256(checkpoint), "onnx_sha256": spec["onnx_sha256"],
        "device": "cpu", "torch": torch.__version__, "onnxruntime": ort.__version__,
        "samples": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("images", type=Path, help="Local directory of JPG, JPEG or PNG images")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--report", type=Path, help="Save a new UTF-8 JSON report")
    output.add_argument("--bundle", type=Path, help="New private directory for Jetson inputs and reference.json")
    args = parser.parse_args()
    try:
        report = compare(args.checkpoint, args.onnx, args.images, args.bundle)
        destination = args.bundle / "reference.json" if args.bundle else args.report
        if destination:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
