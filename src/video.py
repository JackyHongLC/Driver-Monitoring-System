"""Read one recording on its media clock, independent of inference speed."""
import math

import cv2


def frames(capture, fps=None):
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError("固定幀率必須是正的有限數值")
    count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    expected = round(count) if math.isfinite(count) and count >= 1 else None
    index = 0
    previous = -1
    while capture.grab():
        ok, frame = capture.retrieve()
        time_ms = capture.get(cv2.CAP_PROP_POS_MSEC) if fps is None else index * 1000 / fps
        if not math.isfinite(time_ms) or time_ms < 0:
            raise ValueError(f"第 {index + 1} 幀時間無效")
        timestamp = round(time_ms)
        if timestamp <= previous:
            raise ValueError(f"第 {index + 1} 幀時間未遞增，固定幀率影片可指定實際幀率")
        previous = timestamp
        index += 1
        yield timestamp, frame if ok and frame is not None and frame.size else None
    if expected is not None and index < expected:
        raise ValueError(f"只讀到 {index} 幀，少於影片宣告的 {expected} 幀")
