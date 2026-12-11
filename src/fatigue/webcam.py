"""Front-camera preview adapted from feature/fatigue's src/webcam_test.py (ddbda15)."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import cv2


TITLE = "Front camera - eye and mouth detections"


def preview(model, camera, device):
    with ExitStack() as resources:
        capture = cv2.VideoCapture(camera)
        resources.callback(capture.release)
        if not capture.isOpened():
            raise ValueError(f"無法開啟正面鏡頭 {camera}")
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
        resources.callback(cv2.destroyWindow, TITLE)
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError(f"正面鏡頭 {camera} 無法讀取影格")
            result, = model.predict(frame, conf=0.35, device=device, verbose=False, save=False)
            cv2.imshow(TITLE, result.plot())
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="Trusted local fatigue detector .pt file")
    parser.add_argument("--camera", type=int, default=0, help="Front camera index (default 0)")
    parser.add_argument("--device", default="cpu", help="Inference device, e.g. cpu (default) or 0 for CUDA")
    args = parser.parse_args(argv)
    if args.camera < 0:
        parser.error("鏡頭編號須為非負整數")
    if args.weights.suffix.lower() != ".pt" or not args.weights.is_file():
        parser.error("請指定已存在且可信的本機 .pt 疲勞模型權重")
    try:
        from ultralytics import YOLO

        preview(YOLO(str(args.weights.resolve())), args.camera, args.device)
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
