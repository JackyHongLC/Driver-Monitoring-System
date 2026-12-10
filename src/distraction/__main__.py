"""Single-image prediction and optional ONNX export for Jetson integration."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from .deployment import LOGIT_TOLERANCE, OPSET, PROFILES, SIZE, manifest, manifest_path
from .model import PREPROCESS, load_inference_model, predict_frame


def export_onnx(model, sample, destination):
    import onnx
    import onnxruntime as ort

    profile = model.profile
    if (model.codes, model.labels) != PROFILES[profile]:
        raise ValueError("模型與類別表不符")
    if tuple(sample.shape) != (1, 3, *SIZE) or sample.dtype != torch.float32:
        raise ValueError("匯出需要一張符合部署規格的 float32 影像")
    with TemporaryDirectory(dir=destination.parent) as tmp:
        pending = Path(tmp) / destination.name
        torch.onnx.export(model, sample, str(pending), opset_version=OPSET, dynamo=False,
                          input_names=["image"], output_names=["logits"])
        graph = onnx.load(str(pending))
        onnx.helper.set_model_props(graph, {"distraction.profile": profile})
        onnx.checker.check_model(graph)
        onnx.save(graph, str(pending))
        session = ort.InferenceSession(str(pending), providers=["CPUExecutionProvider"])
        logits = session.run(["logits"], {"image": sample.numpy()})[0]
        with torch.inference_mode():
            expected = model(sample).numpy()
        if logits.shape != (1, len(model.codes)) or logits.dtype != np.float32:
            raise ValueError("ONNX 輸出與類別數或資料型別不符")
        if not np.isfinite(expected).all() or not np.isfinite(logits).all():
            raise ValueError("模型輸出包含非有限值")
        np.testing.assert_allclose(logits, expected, rtol=LOGIT_TOLERANCE, atol=LOGIT_TOLERANCE)
        data = manifest(pending, profile)
        manifest_path(pending).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(pending, destination)
        os.replace(manifest_path(pending), manifest_path(destination))
    print(f"ONNX: {destination}, max |diff| = {np.max(np.abs(logits - expected)):.3g}")
    print(f"Manifest: {manifest_path(destination)}, SHA-256 (ONNX): {data['onnx_sha256']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="PyTorch checkpoint, ONNX or local TensorRT engine with manifest")
    parser.add_argument("image", type=Path)
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()
    if args.export_onnx and args.model.suffix.lower() in (".onnx", ".engine"):
        parser.error("--export-onnx 請輸入 PyTorch 權重")
    try:
        model = load_inference_model(args.model)
        with Image.open(args.image) as source:
            image = source.convert("RGB")
        prediction = predict_frame(model, np.asarray(image)[:, :, ::-1], timestamp_ms=0)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(prediction, ensure_ascii=False, indent=2))
    if args.export_onnx:
        export_onnx(model, PREPROCESS(image).unsqueeze(0), args.model.with_suffix(".onnx"))


if __name__ == "__main__":
    main()
