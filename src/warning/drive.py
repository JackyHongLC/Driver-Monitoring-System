"""Time-weighted dashboard alerts. Offline replay keeps its original row format."""
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class WarningPolicy:
    window_ms: int = 30000
    minimum_ms: int = 10000
    perclos: float = .20
    distracted: float = .30
    recovery_ms: int = 1000
    missing_ms: int = 2000

    def __post_init__(self):
        if not 0 < self.minimum_ms <= self.window_ms or min(self.recovery_ms, self.missing_ms) <= 0:
            raise ValueError("時間須為正值，最低有效時間不可超過統計視窗")
        if not (0 < self.perclos <= 1 and 0 < self.distracted <= 1):
            raise ValueError("比例門檻須大於 0 且不超過 1")


class ObservationWindow:
    """Integrate the last known state only between two readable observations."""

    def __init__(self, policy, threshold):
        self.policy = policy
        self.threshold = threshold
        self.intervals = deque()
        self.valid = self.positive = self.misses = 0
        self.previous = self.start = self.last = self.missing_since = None

    def update(self, now, value):
        if self.start is None:
            self.start = now
        if self.previous is not None and now <= self.previous:
            raise ValueError("觀測時間須遞增")
        if self.last is not None and value is not None:
            delta = now - self.previous
            self.valid += delta
            self.positive += delta * self.last
            if self.intervals and self.intervals[-1][1:] == (self.previous, self.last):
                start, _, _ = self.intervals.pop()
            else:
                start = self.previous
            self.intervals.append((start, now, self.last))
        self.previous, self.last = now, value
        cutoff = now - self.policy.window_ms
        while self.intervals and self.intervals[0][0] < cutoff:
            start, end, state = self.intervals.popleft()
            delta = min(cutoff, end) - start
            self.valid -= delta
            self.positive -= delta * state
            if end > cutoff:
                self.intervals.appendleft((cutoff, end, state))

        if value is None:
            if not self.misses:
                self.missing_since = now
            self.misses += 1
        else:
            self.misses = 0
        span = min(now - self.start, self.policy.window_ms)
        ready = self.valid >= self.policy.minimum_ms and self.valid >= .60 * span
        return dict(ratio=self.positive / self.valid if self.valid else None,
                    positive_ms=self.positive, valid_ms=self.valid, ready=ready,
                    threshold=self.threshold, missing_count=self.misses,
                    missing_ms=now - self.missing_since if self.misses else 0)


class DriveWarnings:
    """Keep raw frame labels intact and debounce the actual alert channels."""

    def __init__(self, policy, max_gap_ms):
        self.policy, self.max_gap_ms = policy, max_gap_ms
        self.windows = {}
        self.active = {}

    def _evaluate(self, kind, now, abnormal, trigger, reason):
        # Unknown evidence is neither recovery nor proof of ongoing danger.
        alert = self.active.get(kind)
        if alert is None:
            if not trigger:
                return
            alert = self.active[kind] = dict(id=trigger, reason=reason, clear_since=None)
        if abnormal is False:
            if alert["clear_since"] is None:
                alert["clear_since"] = now
            if now - alert["clear_since"] >= self.policy.recovery_ms:
                del self.active[kind]
                return
        else:
            alert["clear_since"] = None
        alert["held"] = abnormal is not True
        alert["recovery_ms"] = (now - alert["clear_since"] if alert["clear_since"] is not None else None)

    def apply(self, data, warning):
        p = self.policy
        metrics = dict(window_ms=p.window_ms, minimum_ms=p.minimum_ms,
                       recovery_ms=p.recovery_ms, missing_ms=p.missing_ms)
        raw = data["alerts"]
        for view, sample, limit in (("front", warning["closed_eye"], p.perclos),
                                    ("side", warning["distraction"], p.distracted)):
            if sample is None:  # Disabled input, not an obscured camera.
                continue
            front = view == "front"
            loss = "lost" if front else "sideLost"
            kinds = ("eyes", "yawn") if front else ("side",)
            now, state = sample["timestamp_ms"], sample["state"]
            window = self.windows.get(view)
            if window is None or now - window.previous > self.max_gap_ms:
                window = self.windows[view] = ObservationWindow(p, limit)
                for kind in (*kinds, loss):
                    self.active.pop(kind, None)
            value = None if state == "unknown" else state != "clear"
            m = metrics[view] = window.update(now, value)
            unavailable = m["missing_ms"] >= p.missing_ms
            self._evaluate(loss, now, value is None, loss if unavailable else None,
                           "正面眼睛無法判讀" if front else "側面駕駛無法判讀")
            # A high historical fraction may start an alert only on fresh
            # abnormal evidence. Old samples cannot re-trigger after recovery.
            high = value and m["ready"] and m["ratio"] >= limit
            kind = kinds[0]
            if unavailable:
                self.active.pop(kind, None)
            elif front:
                trigger = "eyes" if "eyes" in raw else "perclos" if high else None
                self._evaluate(kind, now, value, trigger,
                               "持續閉眼" if trigger == "eyes" else "閉眼率偏高")
            else:
                trigger = next((a for a in raw if a in ("phone", "distraction")), None)
                self._evaluate(kind, now, value, trigger or ("frequent" if high else None),
                               data["behavior"] if trigger else "分心占比偏高")
            if front:
                mouth = data["mouth"]
                if unavailable and mouth == "無法判讀":
                    self.active.pop("yawn", None)
                else:
                    yawning = None if mouth == "無法判讀" else mouth in ("疑似", "打哈欠")
                    self._evaluate("yawn", now, yawning, "yawn" if "yawn" in raw else None, "打哈欠")

        data["metrics"] = metrics
        data["active_warnings"] = {kind: dict(alert) for kind, alert in self.active.items()}
        data["alerts"] = [alert["id"] for alert in self.active.values()]
