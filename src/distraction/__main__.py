"""Single-image prediction and optional ONNX export for Jetson integration."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .model import PREPROCESS, load_model, predict_frame


def export_onnx(model, sample, destination):
    import onnx
    import onnxruntime as ort

    pending = destination.with_suffix(".pending.onnx")
    torch.onnx.export(model, sample, str(pending), opset_version=17,
                      input_names=["image"], output_names=["logits"])
    onnx.checker.check_model(str(pending))
    session = ort.InferenceSession(str(pending), providers=["CPUExecutionProvider"])
    logits = session.run(["logits"], {"image": sample.numpy()})[0]
    with torch.inference_mode():
        expected = model(sample).numpy()
    np.testing.assert_allclose(logits, expected, rtol=1e-4, atol=1e-4)
    os.replace(pending, destination)
    print(f"ONNX: {destination}, max |diff| = {np.max(np.abs(logits - expected)):.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()
    model = load_model(args.checkpoint)
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    prediction = predict_frame(model, np.asarray(image)[:, :, ::-1], timestamp_ms=0)
    print(json.dumps(prediction, ensure_ascii=False, indent=2))
    if args.export_onnx:
        export_onnx(model, PREPROCESS(image).unsqueeze(0), args.checkpoint.with_suffix(".onnx"))


if __name__ == "__main__":
    main()
