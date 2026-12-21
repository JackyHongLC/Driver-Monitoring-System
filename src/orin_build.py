"""Build and compare the dashboard engines on the target Jetson Orin Nano."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

from .distraction.deployment import verify as verify_side
from .distraction.jetson import inspect_environment
from .fatigue.deploy import verify as verify_front


def check_runtime():
    import cv2
    import tensorrt
    import torch
    import torchvision
    import ultralytics

    print(f"OpenCV {cv2.__version__}, TensorRT {tensorrt.__version__}, "
          f"torch {torch.__version__}, torchvision {torchvision.__version__}, "
          f"Ultralytics {ultralytics.__version__}", flush=True)
    if ultralytics.__version__ != "8.4.56":
        raise ValueError("請使用專案匯出所用的 ultralytics==8.4.56。")
    if not torch.cuda.is_available():
        raise ValueError("PyTorch 無法使用板端 CUDA，請核對 JetPack 與 PyTorch 版本。")
    # A CPU-only torchvision can import successfully and still fail on real detections.
    boxes = torch.tensor([[0., 0., 2., 2.]], device="cuda")
    torchvision.ops.nms(boxes, torch.ones(1, device="cuda"), 0.5).cpu()


def build(output):
    if output.exists():
        raise FileExistsError(f"建置目錄已存在，請使用新路徑：{output}")
    review = inspect_environment()["review"]
    if review:
        raise ValueError("\n".join(review))
    front = Path("results/front-export/front.onnx")
    side = Path("weights/distraction-sam-dd-20261211.onnx")
    bundle = Path("results/board-inputs")
    verify_front(front)
    verify_side(side, "sam_dd")
    if not (bundle / "reference.json").is_file():
        raise ValueError(f"缺少 {bundle}/reference.json，請一併複製板端比對樣本。")
    # Release the CUDA context and framework allocations before starting TensorRT.
    subprocess.run([sys.executable, "-c", "from src.orin_build import check_runtime; check_runtime()"],
                   check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(prefix=output.name + "-build-", dir=output.parent))
    print(f"建置紀錄：{stage}", flush=True)
    # Separate processes release builder memory before the next model is built.
    steps = (
        ("src.fatigue.deploy", front, stage / "front"),
        ("src.distraction.build_engine", side, "--profile", "sam_dd", "--build", stage / "side"),
        ("src.distraction.compare_engine", stage / "side/model.engine", bundle,
         "--with-python", "--report", stage / "side-compare.json"),
    )
    for module, *args in steps:
        subprocess.run([sys.executable, "-m", module, *args], check=True)
    stage.rename(output)
    print(f"python3 -m src.dashboard --fatigue \"{output}/front/front.engine\" "
          f"--distraction \"{output}/side/model.engine\"")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("results/orin"))
    args = parser.parse_args()
    try:
        build(args.output)
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
