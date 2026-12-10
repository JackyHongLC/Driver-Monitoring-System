"""Offline proposal for independent eye-closure and distraction warning timers."""
import argparse
import json
from pathlib import Path

from ..distraction.demo import observations, prepare, score


class Timer:
    """Measure consecutive positive observations on one camera's own clock."""

    def __init__(self, duration_ms, max_gap_ms):
        self.duration = duration_ms
        self.max_gap = max_gap_ms
        self.previous = self.start = None

    def update(self, time, positive):
        if type(time) is not int or time < 0 or (self.previous is not None and time <= self.previous):
            raise ValueError("各路時間須為遞增的非負整數毫秒")
        if self.previous is None or time - self.previous > self.max_gap or not positive:
            self.start = None
        self.previous = time
        elapsed = None
        if positive is None:
            state = "unknown"
        elif not positive:
            state, elapsed = "clear", 0
        else:
            if self.start is None:
                self.start = time
            elapsed = time - self.start
            state = "warning" if elapsed >= self.duration else "pending"
        return dict(timestamp_ms=time, state=state, elapsed_ms=elapsed)


def closed_eyes(face, threshold):
    boxes = face["detections"]
    if face["valid"] is False and boxes is None:
        return None
    if face["valid"] is not True or not isinstance(boxes, list):
        raise ValueError("正面有效旗標與偵測框不符")
    eyes = set()
    for box in boxes:
        label, confidence = box["label"], box["confidence"]
        if label not in ("open_eye", "closed_eye", "yawning") or not score(confidence):
            raise ValueError("眼嘴類別或分數無效")
        if confidence >= threshold and label != "yawning":
            eyes.add(label)
    if len(eyes) == 1:
        return "closed_eye" in eyes
    return None


def validate_thresholds(*, eye_ms, distraction_ms, max_gap_ms, min_score):
    if not all(type(v) is int and v > 0 for v in (eye_ms, distraction_ms, max_gap_ms)) or not score(min_score):
        raise ValueError("時間須為正整數毫秒，分數須在 0 到 1 之間")


def preview(rows, *, eye_ms, distraction_ms, max_gap_ms, min_score):
    validate_thresholds(eye_ms=eye_ms, distraction_ms=distraction_ms, max_gap_ms=max_gap_ms, min_score=min_score)
    eye = Timer(eye_ms, max_gap_ms)
    action = Timer(distraction_ms, max_gap_ms)
    profile = None
    previous = -1
    for number, row in enumerate(rows, 1):
        try:
            time, skew = row["timestamp_ms"], row["skew_ms"]
            face, side = row["fatigue"], row["distraction"]
            ft, st = face["timestamp_ms"], side["timestamp_ms"]
            if (any(type(t) is not int or t < 0 for t in (time, ft, st))
                    or time <= previous or time != min(ft, st)):
                raise ValueError("雙路時間無效")
            previous = time
            view = row.get("unpaired_view")
            if skew is None:
                if ft != st or (face["valid"] and side["valid"]):
                    raise ValueError("未配對資料不符")
                if "unpaired_view" not in row:
                    # Older files lack provenance when both observations are invalid.
                    view = "front" if face["valid"] else "side" if side["valid"] else None
                elif (view not in ("front", "side") or (view == "front" and side["valid"])
                      or (view == "side" and face["valid"])):
                    raise ValueError("未配對來源與觀測不符")
            elif "unpaired_view" in row or type(skew) is not int or skew != st - ft:
                raise ValueError("兩路時間差不符")

            closed = closed_eyes(face, min_score)
            data = prepare([side], example=False)
            distracted = None
            if side["valid"]:
                if profile is not None and profile != data["profile"]:
                    raise ValueError("不可混用分心類別表")
                profile = data["profile"]
                if side["confidence"] >= min_score:
                    distracted = side["class_id"] != data["codes"][0]
            # Unequal frame rates produce placeholders. They are not failed reads.
            eyes = None if view == "side" else eye.update(ft, closed)
            body = None if view == "front" else action.update(st, distracted)
            yield dict(timestamp_ms=time, closed_eye=eyes, distraction=body)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"第 {number} 行雙路觀測無效，{error}") from error
    if previous < 0:
        raise ValueError("沒有雙路觀測")


def add_thresholds(parser):
    parser.add_argument("--eye-ms", type=int, required=True)
    parser.add_argument("--distraction-ms", type=int, required=True)
    parser.add_argument("--max-gap-ms", type=int, required=True)
    parser.add_argument("--min-score", type=float, required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    add_thresholds(parser)
    args = parser.parse_args()
    try:
        rows = preview(observations(args.source), eye_ms=args.eye_ms, distraction_ms=args.distraction_ms,
                       max_gap_ms=args.max_gap_ms, min_score=args.min_score)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        stream = args.output.open("x", encoding="utf-8")
        try:
            with stream:
                for row in rows:
                    print(json.dumps(row), file=stream)
        except BaseException:
            args.output.unlink(missing_ok=True)
            raise
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
