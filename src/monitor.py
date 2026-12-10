"""Pair front-view fatigue and side-view distraction observations from two recordings."""
import argparse
from contextlib import ExitStack, nullcontext
from functools import partial
import json
from pathlib import Path

import cv2

from .video import frames


def load_predictors(fatigue, distraction):
    """Load local weights once for either live acquisition or playback."""
    if not fatigue.is_file() or not distraction.is_file() or fatigue.samefile(distraction):
        raise ValueError("請指定兩份不同且可信的本機權重")
    from .distraction.model import load_inference_model, predict_frame
    from .fatigue.adapter import predict_frame as predict_face

    side_model = load_inference_model(distraction)
    from ultralytics import YOLO

    return (partial(predict_face, YOLO(str(fatigue.resolve()))),
            partial(predict_frame, side_model))


def observe(front, side, fatigue, distraction):
    """A missing tuple is a placeholder. A tuple with no image is a failed read."""
    time = min(item[0] for item in (front, side) if item is not None)
    ft, face = front if front else (time, None)
    st, body = side if side else (time, None)
    row = dict(timestamp_ms=time, skew_ms=st - ft if front and side else None,
               fatigue=fatigue(face, ft), distraction=distraction(body, st))
    if front is None or side is None:
        row["unpaired_view"] = "front" if side is None else "side"
    return row


def pairs(front, side, tolerance_ms):
    """Pair the earliest available timestamps once, preserving unmatched observations."""
    a, b = next(front, None), next(side, None)
    while a is not None or b is not None:
        if b is None or (a is not None and a[0] + tolerance_ms < b[0]):
            yield a, None
            a = next(front, None)
        elif a is None or b[0] + tolerance_ms < a[0]:
            yield None, b
            b = next(side, None)
        else:
            yield a, b
            a, b = next(front, None), next(side, None)


def replay(front, side, output=None, distraction=None, fatigue=None, *, tolerance_ms,
           front_fps=None, side_fps=None, side_offset_ms=0):
    """Omit both predictors and output to inspect timing without running models."""
    if type(tolerance_ms) is not int or tolerance_ms < 0 or type(side_offset_ms) is not int:
        raise ValueError("時間差上限須為非負整數，起始偏移須為整數毫秒")
    if not front.is_file() or not side.is_file() or front.samefile(side):
        raise ValueError("請指定兩個不同的正面與側面錄影檔")
    if output is None:
        if distraction is not None or fatigue is not None:
            raise ValueError("推論需指定輸出路徑")
    elif not callable(distraction) or not callable(fatigue):
        raise ValueError("推論需同時提供兩個模型函式與輸出路徑")
    if output is not None and output.exists():
        raise FileExistsError(output)
    summary = dict(paired=0, both_valid=0, front_only=0, side_only=0, front_invalid=0, side_invalid=0,
                   tolerance_ms=tolerance_ms, side_offset_ms=side_offset_ms,
                   front_fps=front_fps, side_fps=side_fps, max_abs_skew_ms=None,
                   front_max_gap_ms=None, side_max_gap_ms=None)
    previous = {"front": None, "side": None}
    with ExitStack() as stack:
        def recording(path, fps, offset):
            capture = cv2.VideoCapture(str(path))
            stack.callback(capture.release)
            if not capture.isOpened():
                raise ValueError(f"無法開啟錄影 {path.name}")
            return ((time + offset, frame) for time, frame in frames(capture, fps))

        # Both clocks start at the earlier recording's origin.
        front_rows = recording(front, front_fps, max(0, -side_offset_ms))
        side_rows = recording(side, side_fps, max(0, side_offset_ms))
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
        destination = output.open("x", encoding="utf-8") if output is not None else nullcontext()
        try:
            with destination as stream:
                for a, b in pairs(front_rows, side_rows, tolerance_ms):
                    time = min(item[0] for item in (a, b) if item is not None)
                    skew = b[0] - a[0] if a and b else None
                    summary["paired" if a and b else "front_only" if a else "side_only"] += 1
                    ft, face = a if a else (time, None)
                    st, body = b if b else (time, None)
                    summary["front_invalid"] += face is None
                    summary["side_invalid"] += body is None
                    for view, timestamp, frame in (("front", ft, face), ("side", st, body)):
                        if frame is None:
                            continue
                        if previous[view] is not None:
                            key = view + "_max_gap_ms"
                            summary[key] = max(summary[key] or 0, timestamp - previous[view])
                        previous[view] = timestamp
                    if face is not None and body is not None:
                        summary["both_valid"] += 1
                        summary["max_abs_skew_ms"] = max(summary["max_abs_skew_ms"] or 0, abs(skew))
                    if stream is None:
                        continue
                    row = observe(a, b, fatigue, distraction)
                    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
                if summary["paired"] + summary["front_only"] + summary["side_only"] == 0:
                    raise ValueError("兩路皆無影格")
        except BaseException:
            if output is not None:
                output.unlink(missing_ok=True)
            raise
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("front", "side", "fatigue", "output"):
        parser.add_argument("--" + name, type=Path, required=name in ("front", "side"))
    parser.add_argument("--distraction", type=Path, help="Side-view checkpoint, ONNX or local TensorRT engine with manifest")
    parser.add_argument("--check-sync", action="store_true", help="Check video timing without models or output")
    parser.add_argument("--tolerance-ms", type=int, required=True, help="Maximum allowed difference in ms")
    parser.add_argument("--side-offset-ms", type=int, default=0, help="Positive if the side recording starts later")
    parser.add_argument("--front-fps", type=float)
    parser.add_argument("--side-fps", type=float)
    args = parser.parse_args()
    options = dict(tolerance_ms=args.tolerance_ms, side_offset_ms=args.side_offset_ms,
                   front_fps=args.front_fps, side_fps=args.side_fps)
    try:
        if args.check_sync:
            if any((args.fatigue, args.distraction, args.output)):
                parser.error("--check-sync 不使用權重或輸出檔，請移除相關參數")
            summary = replay(args.front, args.side, **options)
        else:
            if not args.output or not all(p and p.is_file() for p in (
                    args.front, args.side, args.fatigue, args.distraction)):
                parser.error("請提供兩路本機錄影、兩份可信的本機權重與輸出路徑")
            fatigue, distraction = load_predictors(args.fatigue, args.distraction)
            summary = replay(args.front, args.side, args.output, distraction, fatigue, **options)
    except (ImportError, OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))
    return 0 if summary["both_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
