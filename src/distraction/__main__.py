"""Single-image prediction and optional ONNX export for Jetson integration."""
import argparse
import json
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from .deployment import LOGIT_TOLERANCE, OPSET, PROFILES, SIZE, manifest, manifest_path
from .model import PREPROCESS, load_inference_model, predict_frame
from .onnx_runtime import load_session, run_logits


def _publish_pair(pending, destination):
    """Keep the old manifest in place until the new model can be published."""
    backup = None
    try:
        if destination.exists():
            # Keep recovery bytes outside staging in case Windows also blocks rollback.
            with destination.open("rb") as src, NamedTemporaryFile(
                dir=destination.parent, prefix="previous-", suffix=".onnx", delete=False
            ) as saved:
                backup = Path(saved.name)
                copyfileobj(src, saved)
        os.replace(pending, destination)
        try:
            os.replace(manifest_path(pending), manifest_path(destination))
        except OSError:
            if backup is None:
                destination.unlink()
            else:
                try:
                    os.replace(backup, destination)
                except OSError as error:
                    recovery, backup = backup, None
                    raise OSError(f"清單替換及模型還原失敗，原模型保存在 {recovery}") from error
            raise
    finally:
        if backup is not None:
            backup.unlink(missing_ok=True)


def _check_export(model, sample, pending):
    from .compare import compare_logits

    session, spec = load_session(pending, model.profile)
    logits = run_logits(session, spec, sample.numpy())
    with torch.inference_mode():
        expected = model(sample).numpy()
    row = compare_logits(expected, logits, model.codes)
    if not row["within_tolerance"] or row["torch_class"] != row["onnx_class"]:
        raise ValueError(
            f"單張比對未通過，PyTorch={row['torch_class']}，ONNX={row['onnx_class']}，"
            f"logits 最大絕對差={row['max_logit_diff']:.6g}，rtol=atol={LOGIT_TOLERANCE}。"
            "請核對輸入影像與執行環境，未替換模型和清單。"
        )
    return row["max_logit_diff"]


def export_onnx(model, sample, destination):
    import onnx

    profile = model.profile
    if (model.codes, model.labels) != PROFILES[profile]:
        raise ValueError("模型與類別表不符")
    if tuple(sample.shape) != (1, 3, *SIZE) or sample.dtype != torch.float32:
        raise ValueError("匯出需要一張符合部署規格的 float32 影像")
    if not torch.isfinite(sample).all():
        raise ValueError("匯出輸入含 NaN 或無限值")
    with TemporaryDirectory(dir=destination.parent) as tmp:
        pending = Path(tmp) / destination.name
        torch.onnx.export(model, sample, str(pending), opset_version=OPSET, dynamo=False,
                          input_names=["image"], output_names=["logits"])
        graph = onnx.load(str(pending))
        onnx.helper.set_model_props(graph, {"distraction.profile": profile})
        try:
            onnx.checker.check_model(graph)
        except onnx.checker.ValidationError as error:
            raise ValueError(f"ONNX 結構檢查失敗：{error}") from error
        onnx.save(graph, str(pending))
        data = manifest(pending, profile)
        manifest_path(pending).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        difference = _check_export(model, sample, pending)
        _publish_pair(pending, destination)
    return difference, data["onnx_sha256"]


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
    if args.export_onnx:
        destination = args.model.with_suffix(".onnx")
        try:
            difference, digest = export_onnx(model, PREPROCESS(image).unsqueeze(0), destination)
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            parser.error(f"ONNX 匯出失敗：{error}")
    print(json.dumps(prediction, ensure_ascii=False, indent=2))
    if args.export_onnx:
        print(f"ONNX: {destination}, max |diff| = {difference:.3g}")
        print(f"Manifest: {manifest_path(destination)}, SHA-256 (ONNX): {digest}")


if __name__ == "__main__":
    main()
