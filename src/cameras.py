"""Check two cameras using host grab completion times, not sensor exposure times."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import time

import cv2
import numpy as np


def _retrieve(capture, grabbed):
    if not grabbed:
        return None
    ok, frame = capture.retrieve()
    if (not ok or not isinstance(frame, np.ndarray) or not frame.size
            or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8):
        return None
    return frame


def read_pair(front, side):
    """Return two (monotonic_ms, BGR or None) tuples. The caller owns both captures."""
    if front is side:
        raise ValueError("請使用兩個不同的攝影機來源")
    front_ok = front.grab()
    front_ms = time.monotonic_ns() // 1_000_000
    side_ok = side.grab()
    side_ms = time.monotonic_ns() // 1_000_000
    # Decode only after both grabs so the first decode cannot delay the second grab.
    return ((front_ms, _retrieve(front, front_ok)), (side_ms, _retrieve(side, side_ok)))


@contextmanager
def open_pair(front, side):
    """Open distinct camera indices and release both captures on every exit."""
    if any(type(i) is not int or i < 0 for i in (front, side)) or front == side:
        raise ValueError("請指定兩個不同的非負整數攝影機編號")
    with ExitStack() as stack:
        def camera(index):
            cap = cv2.VideoCapture(index)
            stack.callback(cap.release)
            if not cap.isOpened():
                raise ValueError(f"無法開啟攝影機 {index}")
            return cap

        yield camera(front), camera(side)


def check_sampling(samples, tolerance_ms):
    if type(samples) is not int or samples < 1:
        raise ValueError("取樣次數必須是正整數")
    if type(tolerance_ms) is not int or tolerance_ms < 0:
        raise ValueError("時間差上限必須是非負整數毫秒")


def check_sync(front, side, *, samples, tolerance_ms):
    """Count paired attempts without saving frames or running inference."""
    check_sampling(samples, tolerance_ms)
    summary = dict(front=front, side=side, samples=samples, tolerance_ms=tolerance_ms,
                   clock="host_monotonic_grab_end_ms", front_readable=0, side_readable=0,
                   both_readable=0, within_tolerance=0, over_tolerance=0, max_abs_skew_ms=None)
    with open_pair(front, side) as (a, b):
        for _ in range(samples):
            (ft, face), (st, body) = read_pair(a, b)
            summary["front_readable"] += face is not None
            summary["side_readable"] += body is not None
            if face is None or body is None:
                continue
            skew = abs(st - ft)
            summary["both_readable"] += 1
            summary["within_tolerance" if skew <= tolerance_ms else "over_tolerance"] += 1
            summary["max_abs_skew_ms"] = max(summary["max_abs_skew_ms"] or 0, skew)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", type=int, required=True, help="Front camera index")
    parser.add_argument("--side", type=int, required=True, help="Side camera index")
    parser.add_argument("--samples", type=int, required=True, help="Number of paired read attempts")
    parser.add_argument("--tolerance-ms", type=int, required=True, help="Maximum grab time difference in ms")
    args = parser.parse_args()
    try:
        summary = check_sync(args.front, args.side, samples=args.samples, tolerance_ms=args.tolerance_ms)
    except (ValueError, cv2.error, OSError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))
    return 0 if summary["within_tolerance"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
