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


def face_signals(face, threshold, yawn_score=None):
    """Return independent eye and yawn evidence. None means indeterminate."""
    boxes = face["detections"]
    if face["valid"] is False and boxes is None:
        return None, None
    if face["valid"] is not True or not isinstance(boxes, list):
        raise ValueError("正面有效旗標與偵測框不符")
    eyes = set()
    yawn_scores = []
    for box in boxes:
        label, confidence = box["label"], box["confidence"]
        if label not in ("open_eye", "closed_eye", "yawning") or not score(confidence):
            raise ValueError("眼嘴類別或分數無效")
        if label == "yawning":
            yawn_scores.append(confidence)
        elif confidence >= threshold:
            eyes.add(label)
    closed = "closed_eye" in eyes if len(eyes) == 1 else None
    # The detector has no negative mouth class. A visible eye without any
    # yawn box can separate two candidates, but an empty frame never can.
    yawning = None
    if yawn_scores and max(yawn_scores) >= (threshold if yawn_score is None else yawn_score):
        yawning = True
    elif eyes and not yawn_scores:
        yawning = False
    return closed, yawning


def closed_eyes(face, threshold):
    return face_signals(face, threshold)[0]


def validate_thresholds(*, eye_ms, distraction_ms, max_gap_ms, min_score):
    if not all(type(v) is int and v > 0 for v in (eye_ms, distraction_ms, max_gap_ms)) or not score(min_score):
        raise ValueError("時間須為正整數毫秒，分數須在 0 到 1 之間")


def distraction_signal(class_id, confidence, normal_id, min_score):
    """Classify a valid side observation before applying the duration timer."""
    if confidence < min_score:
        return None
    return class_id != normal_id


def signals(rows, min_score, *, yawn_score=None):
    """Validate the monitor envelope once and preserve each view's capture time."""
    profile = None
    previous = -1
    last_front = last_side = -1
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

            closed, yawning = face_signals(face, min_score, yawn_score)
            data = prepare([side], example=False)
            distracted = None
            if side["valid"]:
                if profile is not None and profile != data["profile"]:
                    raise ValueError("不可混用分心類別表")
                profile = data["profile"]
                distracted = distraction_signal(side["class_id"], side["confidence"], data["codes"][0], min_score)
            front = body = None
            if view != "side":
                if ft <= last_front:
                    raise ValueError("正面時間未遞增")
                last_front = ft
                front = (ft, closed, yawning)
            if view != "front":
                if st <= last_side:
                    raise ValueError("側面時間未遞增")
                last_side = st
                body = (st, distracted)
            yield time, front, body
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"第 {number} 行雙路觀測無效，{error}") from error
    if previous < 0:
        raise ValueError("沒有雙路觀測")


def preview(rows, *, eye_ms, distraction_ms, max_gap_ms, min_score):
    validate_thresholds(eye_ms=eye_ms, distraction_ms=distraction_ms, max_gap_ms=max_gap_ms, min_score=min_score)
    eye = Timer(eye_ms, max_gap_ms)
    action = Timer(distraction_ms, max_gap_ms)
    for time, front, side in signals(rows, min_score):
        eyes = None if front is None else eye.update(front[0], front[1])
        body = None if side is None else action.update(*side)
        yield dict(timestamp_ms=time, closed_eye=eyes, distraction=body)


def write_rows(rows, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = output.open("x", encoding="utf-8")
    try:
        with stream:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream)
    except BaseException:
        output.unlink(missing_ok=True)
        raise


def add_thresholds(parser, *, required=True):
    parser.add_argument("--eye-ms", type=int, required=required)
    parser.add_argument("--distraction-ms", type=int, required=required)
    parser.add_argument("--max-gap-ms", type=int, required=required)
    parser.add_argument("--min-score", type=float, required=required)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    add_thresholds(parser)
    args = parser.parse_args()
    try:
        rows = preview(observations(args.source), eye_ms=args.eye_ms, distraction_ms=args.distraction_ms,
                       max_gap_ms=args.max_gap_ms, min_score=args.min_score)
        write_rows(rows, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
