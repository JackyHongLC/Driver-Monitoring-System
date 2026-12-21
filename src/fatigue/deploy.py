"""Export a trusted front detector or build its local Ultralytics TensorRT engine."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from ..check_weights import check_weights
from ..distraction.deployment import manifest_path, sha256
from .adapter import LABELS, predict_frame


def verify(path):
    spec = json.loads(manifest_path(path).read_text(encoding="utf-8"))
    if (not isinstance(spec, dict) or spec.get("format") != path.suffix
            or spec.get("sha256") != sha256(path) or not path.stat().st_size
            or not isinstance(spec.get("labels"), list)
            or sorted(spec["labels"]) != sorted(LABELS)):
        raise ValueError("正面檔案與眼嘴清單不符，請核對檔案與版本")
    return spec


def export_onnx(source, folder):
    from ultralytics import YOLO
    import onnx

    check_weights(fatigue=source, require_known=False)
    local = folder / "front.pt"
    shutil.copyfile(source, local)
    model = YOLO(str(local))
    labels = [model.names[i] for i in range(len(model.names))]
    if sorted(labels) != sorted(LABELS):
        raise ValueError("請使用眼嘴偵測權重")
    path = Path(model.export(format="onnx", imgsz=640, batch=1, dynamic=False,
                             simplify=False, opset=17, device="cpu"))
    onnx.checker.check_model(str(path))
    return path, labels


def build_engine(source, folder):
    labels = verify(source)["labels"]
    import torch
    if not torch.cuda.is_available():
        raise ValueError("請在有 CUDA 的目標板上建置")
    from ultralytics.utils.export.engine import onnx2engine

    # A raw trtexec plan lacks the class names consumed by the front adapter.
    metadata = dict(task="detect", names=dict(enumerate(labels)), stride=32,
                    imgsz=[640, 640], batch=1, channels=3, args={"dynamic": False, "nms": False})
    path = folder / "front.engine"
    onnx2engine(str(source.resolve()), output_file=path, half=True, workspace=1, metadata=metadata)
    return path, labels


def smoke_test(path):
    import numpy as np
    from ultralytics import YOLO
    detector = YOLO(str(path.resolve()), task="detect")
    predict_frame(detector, np.zeros((480, 640, 3), dtype=np.uint8), 0,
                  device="cpu" if path.suffix == ".onnx" else "cuda:0")


def deploy(source, output):
    if source.suffix not in (".pt", ".onnx") or not source.is_file():
        raise ValueError("請提供本機正面 .pt 或 .onnx")
    convert = export_onnx if source.suffix == ".pt" else build_engine
    digest = sha256(source)
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=output) as tmp:
        path, labels = convert(source, Path(tmp))
        smoke_test(path)
        if digest != sha256(source):
            raise ValueError("建置期間來源已變更")
        spec = dict(format=path.suffix, sha256=sha256(path), source_sha256=digest,
                    labels=labels, fp16_requested=path.suffix == ".engine")
        manifest_path(path).write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        verify(path)
        target = output / path.name
        manifest_path(path).rename(manifest_path(target))
        path.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    try:
        print(deploy(args.source, args.output))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
