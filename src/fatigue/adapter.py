"""Proposed single-frame adapter for the front-view eye and mouth detector."""
import numpy as np


LABELS = ("closed_eye", "open_eye", "yawning")


def with_mouth_zoom(predict, min_score, yawn_score):
    """Retry a small driver's mouth using the same detector and the two visible eyes."""
    def focused(frame, ms):
        row = predict(frame, ms)
        boxes = row["detections"] or []
        eyes = [box["xyxy"] for box in boxes if box["label"] in LABELS[:2]
                and box["confidence"] >= min_score]
        if len(eyes) != 2 or any(b["label"] == "yawning" and b["confidence"] >= yawn_score for b in boxes):
            return row
        (ax, ay), (bx, by) = [((l+r)/2, (t+b)/2) for l,t,r,b in eyes]
        distance = abs(ax-bx)
        h, w = frame.shape[:2]
        size = int(distance * 4)
        if size < 64 or size >= min(h,w)*.9 or abs(ay-by) > distance*.45:
            return row
        cx, cy = (ax+bx)/2, (ay+by)/2
        x = max(0, min(w-size, round(cx-size/2)))
        y = max(0, min(h-size, round(cy-size*.32)))
        detail = predict(frame[y:y+size, x:x+size].copy(), ms)
        for box in detail["detections"]:
            if box["label"] != "yawning" or box["confidence"] < yawn_score:
                continue
            l,t,r,b = box["xyxy"]
            if abs(x+(l+r)/2-cx) <= distance and y+(t+b)/2 > cy+distance*.4:
                row["detections"].append(dict(box, xyxy=[l+x,t+y,r+x,b+y]))
        return row
    return focused


def predict_frame(model, frame_bgr, timestamp_ms, *, device=None, yawn_floor=0.35):
    """Use the caller's front frame and capture time. No boxes means no detection."""
    if type(timestamp_ms) is not int or timestamp_ms < 0:
        raise ValueError("正面影像時間須為非負整數毫秒。")
    if frame_bgr is None or frame_bgr.size == 0:
        return dict(timestamp_ms=timestamp_ms, valid=False, detections=None)
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
        raise ValueError("正面影像須為 H × W × 3 的 uint8 BGR 畫面。")

    # Keep the fatigue branch's confidence setting. The caller owns the model and device.
    options = {} if device is None else {"device": device}
    (result,) = model.predict(frame_bgr, conf=min(0.35, yawn_floor), verbose=False, **options)
    boxes = result.boxes
    if boxes is None:
        raise ValueError("模型未回傳偵測框欄位，請核對是否使用眼嘴偵測模型。")
    names = result.names
    if isinstance(names, dict) and set(names) != set(range(len(LABELS))):
        raise ValueError("疲勞模型的類別編號應為 0、1、2。")
    if len(names) != len(LABELS) or {names[i] for i in range(len(names))} != set(LABELS):
        raise ValueError("疲勞模型類別須包含 closed_eye、open_eye 和 yawning。")

    height, width = frame_bgr.shape[:2]
    if tuple(getattr(result, "orig_shape", (height, width))) != (height, width):
        raise ValueError("偵測結果的原圖尺寸與正面影像不符。")
    detections = []
    for category, confidence, xyxy in zip(
            boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True):
        if category not in range(len(names)) or not 0 <= confidence <= 1:
            raise ValueError("眼嘴類別編號或信心分數無效。")
        x1, y1, x2, y2 = xyxy
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("眼嘴偵測框須位於正面原圖內，且寬高皆須大於零。")
        label = names[int(category)]
        if label == "yawning" or confidence >= 0.35:
            detections.append(dict(label=label, confidence=confidence, xyxy=xyxy))
    return dict(timestamp_ms=timestamp_ms, valid=True, detections=detections)
