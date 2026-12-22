"""Object + pose based side-view distraction predictor compatible with sam_dd."""
from functools import partial
import math
from pathlib import Path

import numpy as np

from .deployment import PROFILES


PROFILE = "sam_dd"
CODES, LABELS = PROFILES[PROFILE]

# COCO class IDs used for background-invariant distraction cues.
PERSON_CLASS = 0
BOTTLE_CLASS = 39
CUP_CLASS = 41
PHONE_CLASS = 67
PHONE_MIN_SCORE = 0.38

# COCO 17-keypoint indices.
NOSE = 0
LEFT_EYE, RIGHT_EYE = 1, 2
LEFT_EAR, RIGHT_EAR = 3, 4
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _point_to_box_dist(pt, box):
    x, y = pt[0], pt[1]
    x1, y1, x2, y2 = box
    dx = max(x1 - x, 0.0, x - x2)
    dy = max(y1 - y, 0.0, y - y2)
    return math.hypot(dx, dy)


def _kp(keypoints, idx, min_conf=0.35):
    if keypoints is None or idx >= len(keypoints):
        return None
    x, y, conf = keypoints[idx]
    if conf < min_conf or (x == 0.0 and y == 0.0):
        return None
    return (float(x), float(y), float(conf))


def _head_scale(keypoints, person_box, frame_shape):
    candidates = []
    ls = _kp(keypoints, LEFT_SHOULDER)
    rs = _kp(keypoints, RIGHT_SHOULDER)
    if ls and rs:
        candidates.append(_dist(ls, rs) * 0.55)
    for ear_i in (LEFT_EAR, RIGHT_EAR):
        ear = _kp(keypoints, ear_i)
        if not ear:
            continue
        for sh in (ls, rs):
            if sh:
                candidates.append(_dist(ear, sh) * 0.85)
    if person_box is not None:
        x1, y1, x2, y2 = person_box
        candidates.append((y2 - y1) * 0.22)
        candidates.append((x2 - x1) * 0.30)
    h, w = frame_shape[:2]
    if not candidates:
        candidates.append(min(h, w) * 0.18)
    return max(25.0, max(candidates))


def _make_prediction(timestamp_ms, class_id, confidence):
    index = CODES.index(class_id)
    confidence = float(min(0.99, max(0.01, confidence)))
    rest = (1.0 - confidence) / (len(CODES) - 1)
    probs = {code: (confidence if i == index else rest) for i, code in enumerate(CODES)}
    return dict(
        timestamp_ms=timestamp_ms,
        valid=True,
        class_id=class_id,
        label=LABELS[index],
        confidence=confidence,
        probabilities=probs,
    )


def _choose_side(target_pt, keypoints, default="right"):
    lw = _kp(keypoints, LEFT_WRIST, 0.30)
    rw = _kp(keypoints, RIGHT_WRIST, 0.30)
    if lw and rw:
        return "left" if _dist(target_pt, lw) < _dist(target_pt, rw) else "right"
    if lw:
        return "left"
    if rw:
        return "right"
    le = _kp(keypoints, LEFT_EAR, 0.30)
    re = _kp(keypoints, RIGHT_EAR, 0.30)
    if le and re:
        return "left" if _dist(target_pt, le) < _dist(target_pt, re) else "right"
    return default


def classify_scene(objects, keypoints, person_box, frame_shape, timestamp_ms):
    """Map detected objects and driver pose keypoints into sam_dd distraction classes.

    objects: sequence of dicts with keys {"cls": int, "conf": float, "xyxy": (x1, y1, x2, y2)}
    keypoints: optional (17, 3) array-like of (x, y, conf) for the primary person
    person_box: optional (x1, y1, x2, y2) bounding box of the primary person
    """
    scale = _head_scale(keypoints, person_box, frame_shape)

    nose = _kp(keypoints, NOSE)
    le = _kp(keypoints, LEFT_EAR)
    re = _kp(keypoints, RIGHT_EAR)
    leye = _kp(keypoints, LEFT_EYE)
    reye = _kp(keypoints, RIGHT_EYE)
    ls = _kp(keypoints, LEFT_SHOULDER)
    rs = _kp(keypoints, RIGHT_SHOULDER)
    lw = _kp(keypoints, LEFT_WRIST, 0.35)
    rw = _kp(keypoints, RIGHT_WRIST, 0.35)

    ears = [p for p in (le, re) if p is not None]
    face_pts = [p for p in (nose, le, re, leye, reye) if p is not None]
    shoulders = [p for p in (ls, rs) if p is not None]
    shoulder_y = sum(p[1] for p in shoulders) / len(shoulders) if shoulders else None

    # 1. Cell phone detected -> call (near ear) or texting/holding phone.
    # Reject weak object matches before the action heuristic raises their score.
    phones = [o for o in objects if o["cls"] == PHONE_CLASS and o["conf"] >= PHONE_MIN_SCORE]
    if phones:
        best_phone = max(phones, key=lambda o: o["conf"])
        x1, y1, x2, y2 = best_phone["xyxy"]
        center = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
        conf = min(0.98, max(0.82, 0.65 + 0.35 * best_phone["conf"]))
        near_ear = any(_point_to_box_dist(ear, best_phone["xyxy"]) <= 0.95 * scale for ear in ears)
        if not near_ear and nose is not None:
            near_ear = _point_to_box_dist(nose, best_phone["xyxy"]) <= 0.85 * scale and center[1] <= nose[1] + 0.45 * scale
        side = _choose_side(center, keypoints)
        if near_ear:
            return _make_prediction(timestamp_ms, "sam2" if side == "left" else "sam3", conf)
        return _make_prediction(timestamp_ms, "sam4" if side == "left" else "sam5", conf)

    # 2. Bottle or cup raised near face or held by a raised wrist -> drinking (sam1).
    drinks = [o for o in objects if o["cls"] in (BOTTLE_CLASS, CUP_CLASS) and o["conf"] >= 0.28]
    if drinks and (face_pts or shoulders):
        for drink in sorted(drinks, key=lambda o: o["conf"], reverse=True):
            box = drink["xyxy"]
            near_face = any(_point_to_box_dist(pt, box) <= 1.25 * scale for pt in face_pts)
            held_high = False
            if shoulder_y is not None:
                for wrist in (lw, rw):
                    if wrist and wrist[1] <= shoulder_y + 0.30 * scale and _point_to_box_dist(wrist, box) <= 0.85 * scale:
                        held_high = True
                        break
            if near_face or held_high:
                conf = min(0.96, max(0.80, 0.60 + 0.40 * drink["conf"]))
                return _make_prediction(timestamp_ms, "sam1", conf)

    # 3. Hand/wrist held right against ear (occluded phone call).
    for side, wrist, ear in (("left", lw, le), ("right", rw, re)):
        if wrist is None or wrist[2] < 0.45:
            continue
        target_ears = [ear] if ear is not None else ears
        if any(_dist(wrist, e) <= 0.58 * scale for e in target_ears):
            return _make_prediction(timestamp_ms, "sam2" if side == "left" else "sam3", 0.78)

    # 4. Looking down (sam9) via nose drop relative to ears and shoulders.
    if nose is not None and ears and shoulder_y is not None:
        ear_y = sum(p[1] for p in ears) / len(ears)
        drop_below_ear = (nose[1] - ear_y) / scale
        above_shoulder = (shoulder_y - nose[1]) / scale
        if drop_below_ear >= 0.26 or (drop_below_ear >= 0.14 and above_shoulder <= 0.30):
            conf = min(0.92, max(0.76, 0.72 + 0.35 * max(drop_below_ear, 0.0)))
            return _make_prediction(timestamp_ms, "sam9", conf)

    # 5. Driver visible without distraction cues -> normal driving (sam0).
    upper_visible = sum(1 for idx in range(7) if _kp(keypoints, idx) is not None)
    has_person = upper_visible >= 2 or any(o["cls"] == PERSON_CLASS and o["conf"] >= 0.40 for o in objects)
    if has_person:
        return _make_prediction(timestamp_ms, "sam0", 0.90)

    # No driver detected -> low confidence so warning timers treat as unknown.
    return _make_prediction(timestamp_ms, "sam0", 0.20)


class YoloPoseDistraction:
    """Combines YOLO object detection (phone/bottle/cup) and YOLO pose keypoints."""

    profile = PROFILE
    codes = CODES
    labels = LABELS

    def __init__(self, det_weights: Path, pose_weights: Path, *, device=None, half=False, imgsz=416, pose_imgsz=320,
                 model_factory=None):
        if not det_weights.is_file():
            raise ValueError(f"找不到物件偵測權重：{det_weights}")
        if not pose_weights.is_file():
            raise ValueError(f"找不到骨架偵測權重：{pose_weights}")
        if model_factory is None:
            from ultralytics import YOLO
            model_factory = YOLO
        self.det_model = model_factory(str(det_weights.resolve()), task="detect")
        self.pose_model = model_factory(str(pose_weights.resolve()), task="pose")
        self.device = device
        self.imgsz = imgsz
        self.pose_imgsz = pose_imgsz
        self.half = bool(half)

    def predict_frame(self, frame_bgr, timestamp_ms):
        if type(timestamp_ms) is not int or timestamp_ms < 0:
            raise ValueError("側面影像時間須為非負整數毫秒。")
        if frame_bgr is None or frame_bgr.size == 0:
            return dict(timestamp_ms=timestamp_ms, valid=False, class_id=None,
                        label=None, confidence=None, probabilities=None)
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
            raise ValueError("側面影像須為 H × W × 3 的 uint8 BGR 畫面。")

        kwargs = dict(verbose=False)
        if self.half:
            kwargs["half"] = True
        if self.device is not None:
            kwargs["device"] = self.device

        (det_res,) = self.det_model.predict(
            frame_bgr, conf=0.22, imgsz=self.imgsz,
            classes=[PERSON_CLASS, BOTTLE_CLASS, CUP_CLASS, PHONE_CLASS], **kwargs
        )
        (pose_res,) = self.pose_model.predict(frame_bgr, conf=0.25, imgsz=self.pose_imgsz, **kwargs)

        objects = []
        if det_res.boxes is not None and len(det_res.boxes):
            for cls_id, conf, xyxy in zip(
                det_res.boxes.cls.tolist(), det_res.boxes.conf.tolist(), det_res.boxes.xyxy.tolist(), strict=True
            ):
                objects.append(dict(cls=int(cls_id), conf=float(conf), xyxy=tuple(float(v) for v in xyxy)))

        # A steering wheel can resemble a phone at the reduced input size.
        # Recheck only phone candidates, preserving the fast path for other frames.
        if self.imgsz < 640 and any(o["cls"] == PHONE_CLASS and o["conf"] >= PHONE_MIN_SCORE
                                    for o in objects):
            (detail,) = self.det_model.predict(frame_bgr, conf=PHONE_MIN_SCORE,
                                               imgsz=640, classes=[PHONE_CLASS], **kwargs)
            objects = [o for o in objects if o["cls"] != PHONE_CLASS]
            if detail.boxes is not None:
                for conf, xyxy in zip(detail.boxes.conf.tolist(), detail.boxes.xyxy.tolist(), strict=True):
                    objects.append(dict(cls=PHONE_CLASS, conf=float(conf), xyxy=tuple(xyxy)))

        keypoints = None
        person_box = None
        if pose_res.boxes is not None and len(pose_res.boxes) and pose_res.keypoints is not None:
            boxes_xyxy = pose_res.boxes.xyxy.tolist()
            # Choose the largest detected person in the camera view as the driver.
            best_i = max(range(len(boxes_xyxy)),
                         key=lambda i: (boxes_xyxy[i][2] - boxes_xyxy[i][0]) * (boxes_xyxy[i][3] - boxes_xyxy[i][1]))
            person_box = tuple(float(v) for v in boxes_xyxy[best_i])
            kdata = pose_res.keypoints.data
            if kdata is not None and len(kdata) > best_i:
                keypoints = kdata[best_i].tolist()

        prediction = classify_scene(objects, keypoints, person_box, frame_bgr.shape, timestamp_ms)
        names = {PHONE_CLASS: "手機", CUP_CLASS: "杯子", BOTTLE_CLASS: "水瓶"}
        prediction["detections"] = [
            dict(label=names[o["cls"]], xyxy=o["xyxy"], confidence=o["conf"])
            for o in objects if o["cls"] in names and o["conf"] >= PHONE_MIN_SCORE]
        if person_box:
            prediction["detections"].append(dict(label="駕駛", xyxy=person_box))
        return prediction


def load_yolo_pose_predictor(det_weights: Path, pose_weights: Path, *, device=None):
    engine = YoloPoseDistraction(det_weights, pose_weights, device=device)
    return partial(engine.predict_frame)
