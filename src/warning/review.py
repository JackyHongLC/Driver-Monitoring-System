"""Compare side-camera warning onsets with manually reviewed time intervals."""
import hashlib
import json


def _timeline(intervals):
    """Validate half-open intervals and join touching labels of the same state."""
    if not isinstance(intervals, list):
        raise ValueError("intervals 須為側面標註清單")
    spans = []
    for number, item in enumerate(intervals, 1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {number} 段標註格式無效")
        start, end, state = item.get("start_ms"), item.get("end_ms"), item.get("state")
        if (type(start) is not int or type(end) is not int or not 0 <= start < end
                or state not in ("normal", "distracted")):
            raise ValueError(f"第 {number} 段標註的時間或狀態無效")
        if spans and start < spans[-1][1]:
            raise ValueError(f"第 {number} 段標註與前段重疊或時間未遞增")
        if spans and start == spans[-1][1] and state == spans[-1][2]:
            start = spans.pop()[0]
        spans.append((start, end, state))
    return spans


def review(episodes, intervals):
    """Add a verdict only to triggered episodes, requiring coverage through the onset."""
    spans = iter(_timeline(intervals))
    span = next(spans, None)
    counts = dict(false_alarm=0, supported=0, unverified=0)
    for episode in episodes:
        start, onset = episode["start_ms"], episode["warning_ms"]
        if onset is None:
            continue
        while span and span[1] <= start:
            span = next(spans, None)
        verdict = "unverified"
        if span and span[0] <= start and onset < span[1]:
            verdict = "false_alarm" if span[2] == "normal" else "supported"
        episode["verdict"] = verdict
        counts[verdict] += 1
    return counts


def review_file(episodes, monitor_sha256, annotations):
    """Bind labels to the exact monitor recording and retain only anonymous results."""
    raw = annotations.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("monitor_sha256"), str):
        raise ValueError("標註檔須包含 monitor_sha256 和 intervals")
    if data["monitor_sha256"].lower() != monitor_sha256:
        raise ValueError("標註檔與雙路觀測的 SHA-256 不符")
    counts = review(episodes, data.get("intervals"))
    return dict(monitor_sha256=monitor_sha256, annotations_sha256=hashlib.sha256(raw).hexdigest(), counts=counts)
