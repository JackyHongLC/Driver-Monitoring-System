"""Render one dual-view warning row without retaining frames or opening a window."""
import cv2
import numpy as np


# OpenCV uses BGR. The text carries the same distinction as the accent color.
STATES = {
    None: ("NO SAMPLE", (115, 96, 83), "No new observation on this channel"),
    "unknown": ("UNKNOWN", (139, 73, 100), "Cannot interpret this sample"),
    "clear": ("CLEAR", (88, 108, 7), "Channel timer reset"),
    "pending": ("PENDING", (4, 91, 162), "Below the duration threshold"),
    "warning": ("WARNING", (44, 41, 193), "Duration threshold reached"),
}
INK = (61, 42, 21)
MUTED = (113, 91, 70)
WHITE = (255, 255, 255)
YAWN_STATES = {
    "idle": "Idle", "pending": "Timing", "counted": "+1", "held": "Held",
    "separating": "Separating", "unknown": "Unknown",
}

# Hershey fonts only support ASCII here. The two profiles share labels but not class IDs.
ACTION_NAMES = {
    "正常駕駛": "Normal driving",
    "右手傳訊息": "Texting (right)",
    "左手傳訊息": "Texting (left)",
    "右手講電話": "Phone (right)",
    "左手講電話": "Phone (left)",
    "操作音響": "Adjusting radio",
    "喝飲料": "Drinking",
    "喝水": "Drinking water",
    "伸手到後座": "Reaching back",
    "整理頭髮或化妝": "Hair or makeup",
    "整理頭髮": "Fixing hair",
    "調整眼鏡": "Adjusting glasses",
    "與乘客交談": "Talking to passenger",
    "低頭": "Looking down",
}


def _text(panel, text, x, y, scale, color=INK, thickness=1, *, width=None):
    font = cv2.FONT_HERSHEY_SIMPLEX
    if width is not None:
        size, _ = cv2.getTextSize(text, font, scale, thickness)
        scale *= min(1, width / size[0])
    cv2.putText(panel, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _card(panel, left, title, sample, action=None):
    if sample is None:
        state, stamp, elapsed = None, None, None
    else:
        state, stamp, elapsed = sample["state"], sample["timestamp_ms"], sample["elapsed_ms"]
    label, accent, hint = STATES[state]
    right = left + 443
    cv2.rectangle(panel, (left, 96), (right, 375), WHITE, -1)
    cv2.rectangle(panel, (left, 96), (right, 102), accent, -1)
    x = left + 24
    _text(panel, title, x, 143, .65, INK, 2)
    _text(panel, label, x, 202, 1.55, accent, 3)
    if action is not None and sample is not None:
        if state == "unknown":
            hint = "LOW CONFIDENCE"
        cv2.rectangle(panel, (x, 243), (x + 66, 271), (243, 237, 229), -1)
        _text(panel, action["class_id"], x + 8, 263, .54, INK, 2, width=50)
        _text(panel, ACTION_NAMES[action["label"]], x + 78, 264, .6, INK, 2, width=220)
        _text(panel, f"{action['confidence']:.1%}", x + 310, 264, .6, INK, 2, width=85)
    _text(panel, hint, x, 232, .55, MUTED)
    cv2.line(panel, (x, 280), (right - 24, 280), (231, 223, 215), 1)
    for offset, name, value in ((0, "SAMPLE TIME", stamp), (208, "DURATION", elapsed)):
        _text(panel, name, x + offset, 307, .5, MUTED)
        text = "--" if value is None else f"{value} ms"
        _text(panel, text, x + offset, 346, .8, INK, 2, width=186)


def render_panel(warning, *, example=False, action=None, yawn=None, yawn_window_ms=None):
    """Return a fresh 960 x 400 uint8 BGR image for a warning.replay.preview row."""
    panel = np.full((400, 960, 3), INK, dtype=np.uint8)
    _text(panel, "DRIVER MONITOR", 24, 58, .92, WHITE, 2)
    badge = (128, 218, 251) if example else (210, 233, 148)
    cv2.rectangle(panel, (314, 26), (519, 69), badge, -1)
    source = "SYNTHETIC DEMO" if example else "LIVE TRIAL"
    (width, _), _ = cv2.getTextSize(source, cv2.FONT_HERSHEY_SIMPLEX, .59, 2)
    _text(panel, source, 417 - width // 2, 54, .59, INK, 2)
    _text(panel, "TIME", 608, 55, .58, (216, 201, 183))
    _text(panel, f"{warning['timestamp_ms']} ms", 680, 59, .95, WHITE, 2, width=252)
    _card(panel, 24, "FRONT / EYE CLOSURE", warning["closed_eye"])
    if yawn is not None and warning["closed_eye"] is not None:
        interval = f" in {yawn_window_ms / 1000:g}s" if yawn_window_ms else ""
        label = f"Yawn candidates: {yawn['count']}{interval}   {YAWN_STATES[yawn['state']]}"
        _text(panel, label, 48, 264, .57, STATES["unknown"][1] if yawn["frequent"] else INK, 2, width=395)
    _card(panel, 492, "SIDE / DISTRACTION", warning["distraction"], action)
    return panel
