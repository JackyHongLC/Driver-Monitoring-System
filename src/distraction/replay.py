"""Run the existing single-frame classifier on a local recording."""
import argparse
import json
import math
from pathlib import Path

import cv2

from src.video import frames as video_frames
from .model import load_inference_model, predict_frame


def _write_rows(model, capture, stream, fps, max_gap_ms):
    count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    expected = round(count) if math.isfinite(count) and count >= 1 else None
    frames = valid = markers = 0
    previous = None
    for timestamp, frame in video_frames(capture, fps):
        if previous is not None and max_gap_ms is not None and timestamp - previous > max_gap_ms:
            missing = predict_frame(model, None, previous + max_gap_ms)
            print(json.dumps(missing), file=stream)
            markers += 1
        row = predict_frame(model, frame, timestamp)
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
        previous = timestamp
        frames += 1
        valid += int(row["valid"])

    if not valid:
        raise ValueError("影片沒有可辨識的影格")
    return {"time_source": "video_ms" if fps is None else "fixed_fps", "fps_override": fps,
            "reported_frames": expected, "frames": frames, "valid_frames": valid,
            "invalid_frames": frames - valid, "max_gap_ms": max_gap_ms, "gap_markers": markers}


def replay(model, video, output, *, fps=None, max_gap_ms=None):
    """Write one observation per frame, plus optional invalid markers for long gaps."""
    if not video.is_file():
        raise ValueError("請指定本機錄影檔")
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError("--fps 必須是正的有限數值")
    if max_gap_ms is not None and max_gap_ms < 1:
        raise ValueError("--max-gap-ms 必須是正整數")

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError("無法開啟錄影，請核對檔案與解碼格式")
        output.parent.mkdir(parents=True, exist_ok=True)
        stream = output.open("x", encoding="utf-8")
        try:
            with stream:
                return _write_rows(model, capture, stream, fps, max_gap_ms)
        except BaseException:
            # Only remove the new, incomplete output created by this call.
            output.unlink(missing_ok=True)
            raise
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="PyTorch checkpoint, ONNX or local TensorRT engine with manifest")
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New local JSONL file")
    parser.add_argument("--fps", type=float, help="Override timestamps for known constant-rate video")
    parser.add_argument("--max-gap-ms", type=int, help="Mark observations unavailable after this gap")
    args = parser.parse_args()
    try:
        model = load_inference_model(args.model)
        summary = replay(model, args.video, args.output, fps=args.fps, max_gap_ms=args.max_gap_ms)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.error(str(error))
    print(json.dumps({"profile": model.profile, **summary}, indent=2))


if __name__ == "__main__":
    main()
