"""Optional local status window. Run this module alone for a camera-free demo."""
from contextlib import contextmanager, suppress
import os
import sys

import cv2

from .panel import render_panel


TITLE = "Driver Monitor"


@contextmanager
def window(enabled, *, example=False):
    """Yield a warning consumer. A false return requests a clean stop."""
    if not enabled:
        yield lambda warning, *, action=None: True
        return
    if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise RuntimeError("找不到圖形桌面，請移除 --display 並使用離線回放")
    cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
    try:
        def show(warning, wait_ms=1, *, action=None):
            cv2.imshow(TITLE, render_panel(warning, example=example, action=action))
            key = cv2.waitKey(wait_ms) & 0xff
            if key in (27, ord("q"), ord("Q")):
                return False
            try:
                return cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) > 0
            except cv2.error:
                # Some backends remove the window handle immediately on close.
                return False

        yield show
    finally:
        with suppress(cv2.error):
            cv2.destroyWindow(TITLE)


def main():
    from ..warning.replay import preview
    from .warnings import EXAMPLE_THRESHOLDS, example_observations, split_actions

    try:
        rows, actions = split_actions(example_observations())
        with window(True, example=True) as show:
            for warning, action in zip(preview(rows, **EXAMPLE_THRESHOLDS), actions, strict=True):
                if not show(warning, 500, action=action):
                    break
    except (RuntimeError, cv2.error) as error:
        raise SystemExit(f"無法顯示預警視窗，請確認桌面與 OpenCV 視窗支援。{error}") from error


if __name__ == "__main__":
    main()
