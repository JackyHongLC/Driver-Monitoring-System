"""Build a standalone playback page from warnings, dual observations or a synthetic drive."""
import argparse
import hashlib
import json
from itertools import tee
from pathlib import Path

from ..distraction.demo import observations
from ..warning.onsets import WarningOnsets
from ..warning.replay import add_thresholds, preview
from ..warning.review import review_file
from ..warning.yawns import add_yawn_thresholds, analyze


EXAMPLE_THRESHOLDS = dict(eye_ms=1000, distraction_ms=2000, max_gap_ms=750, min_score=.7)
EXAMPLE_YAWNS = dict(min_yawn_ms=500, separation_ms=500, window_ms=4000, min_count=2)


def example_observations():
    """Exercise the actual warning timers, including simultaneous and missing observations."""
    normal, distracted, missing = observations(None)
    rows = []
    for time in range(0, 8001, 500):
        label = "closed_eye" if 1500 <= time < 4000 else "open_eye"
        boxes = [] if time == 5000 else [dict(label=label, confidence=.95)]
        if time in (500, 1000, 2500, 3000, 3500):
            boxes.append(dict(label="yawning", confidence=.9))
        action = distracted if 1000 <= time < 4500 else normal
        if time in (5500, 6500):
            action = missing
        rows.append(dict(timestamp_ms=time, skew_ms=None if time == 6500 else 0,
                         fatigue=dict(timestamp_ms=time, valid=True, detections=boxes),
                         distraction=dict(action, timestamp_ms=time)))
    return rows


def example_rows():
    return list(preview(example_observations(), **EXAMPLE_THRESHOLDS))


def split_actions(rows):
    """Consume one action after preview validates each observation, even on split pairs."""
    def current(row):
        side = row["distraction"]
        if side["valid"]:
            return {key: side[key] for key in ("class_id", "label", "confidence")}
        return None

    inputs, originals = tee(rows)
    return inputs, map(current, originals)


def milliseconds(value):
    # Integers embedded into JavaScript must be exactly representable.
    return type(value) is int and 0 <= value <= 2**53 - 1


def validated(rows):
    """Keep only display fields and validate the two independent capture clocks."""
    previous = {"closed_eye": -1, "distraction": -1}
    last = -1
    for number, row in enumerate(rows, 1):
        try:
            time = row["timestamp_ms"]
            if not milliseconds(time) or time <= last:
                raise ValueError("時間須為遞增的非負整數毫秒")
            last = time
            clean = dict(timestamp_ms=time)
            stamps = []
            for name in previous:
                channel = row[name]
                if channel is None:
                    clean[name] = None
                    continue
                stamp, state, elapsed = channel["timestamp_ms"], channel["state"], channel["elapsed_ms"]
                if not milliseconds(stamp) or stamp <= previous[name]:
                    raise ValueError("通道時間未遞增或無效")
                if state not in ("unknown", "clear", "pending", "warning"):
                    raise ValueError("無效的預警狀態")
                if state == "unknown":
                    if elapsed is not None:
                        raise ValueError("未知狀態的持續時間須為 null")
                elif (not milliseconds(elapsed) or elapsed > stamp or
                      (state == "clear" and elapsed != 0) or (state == "warning" and elapsed == 0)):
                    raise ValueError("持續時間與預警狀態不符")
                stamps.append(stamp)
                previous[name] = stamp
                clean[name] = dict(timestamp_ms=stamp, state=state, elapsed_ms=elapsed)
            if not stamps or time != min(stamps):
                raise ValueError("資料列時間必須對應較早的通道時間")
            yield clean
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"第 {number} 行預警資料無效，{error}") from error
    if last < 0:
        raise ValueError("沒有可播放的預警紀錄")


def _write_page(clean, output, *, example, annotations=None, monitor_sha256=None, **details):
    tracker = WarningOnsets()
    starts, events = [], []
    start_index = None
    for i, row in enumerate(clean):
        started = tracker.update(row)
        if started:
            starts.append(i)
        side = row["distraction"]
        if annotations is None or side is None:
            continue
        if side["state"] == "pending" and side["elapsed_ms"] == 0:
            start_index = i
        if "distraction" in started:
            events.append(dict(start_index=start_index, index=i,
                               start_ms=clean[start_index]["distraction"]["timestamp_ms"],
                               warning_ms=side["timestamp_ms"]))
    if annotations is not None:
        if not any(r["distraction"] and r["distraction"]["state"] != "unknown" for r in clean):
            raise ValueError("沒有達到信心門檻的有效側面取樣")
        result = review_file(events, monitor_sha256, annotations)
        details["review"] = dict(counts=result["counts"], events=events)
    data = dict(example=example, rows=clean, starts=starts, **details)
    template = Path(__file__).with_name("warnings.html").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(template.replace("/* WARNING_DATA */", payload))


def render_monitor(source, output, *, eye_ms, distraction_ms, max_gap_ms, min_score,
                   yawn_thresholds=None, annotations=None):
    thresholds = dict(eye_ms=eye_ms, distraction_ms=distraction_ms, max_gap_ms=max_gap_ms, min_score=min_score)
    if annotations is not None and source is None:
        raise ValueError("人工標註須搭配雙路觀測檔")
    digest = hashlib.sha256() if annotations is not None else None
    # Advance all consumers together so the source is read once, even for a split camera pair.
    source_rows = example_observations() if source is None else observations(source, digest=digest)
    inputs, candidates = split_actions(source_rows)
    details = {}
    if yawn_thresholds is not None:
        inputs, front_inputs = tee(inputs)
        events = analyze(front_inputs, **yawn_thresholds, max_gap_ms=max_gap_ms,
                         min_score=min_score, aligned=True)
        details = dict(yawn_thresholds=yawn_thresholds, yawns=[])
    warnings = validated(preview(inputs, **thresholds))
    clean, actions = [], []
    for warning, action in zip(warnings, candidates, strict=True):
        clean.append(warning)
        actions.append(action)
        if yawn_thresholds is not None:
            details["yawns"].append(next(events))
    _write_page(clean, output, example=source is None, actions=actions, thresholds=thresholds,
                annotations=annotations, monitor_sha256=digest.hexdigest() if digest else None, **details)


def render(source, output):
    if source is None:
        render_monitor(None, output, **EXAMPLE_THRESHOLDS, yawn_thresholds=EXAMPLE_YAWNS)
    else:
        _write_page(list(validated(observations(source))), output, example=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, help="Warning JSONL. Omit for a synthetic example.")
    parser.add_argument("--monitor", type=Path, help="Dual observation JSONL. Requires all four thresholds.")
    parser.add_argument("--annotations", type=Path, help="Manual side-view intervals for --monitor (JSON)")
    add_thresholds(parser, required=False)
    add_yawn_thresholds(parser.add_argument_group("Optional yawn count with --monitor (provide all four)"),
                        required=False)
    parser.add_argument("--output", type=Path, required=True, help="New local HTML file")
    args = parser.parse_args()
    thresholds = {key: getattr(args, key) for key in EXAMPLE_THRESHOLDS}
    yawns = {key: getattr(args, key) for key in EXAMPLE_YAWNS if getattr(args, key) is not None}
    if args.annotations is not None and args.monitor is None:
        parser.error("人工標註須搭配 --monitor")
    if yawns and (args.monitor is None or yawns.keys() != EXAMPLE_YAWNS.keys()):
        parser.error("哈欠計次須搭配 --monitor 並指定 --min-yawn-ms、--separation-ms、--window-ms、--min-count")
    try:
        if args.monitor is not None:
            if args.source is not None or None in thresholds.values():
                parser.error("--monitor 須單獨使用並指定 --eye-ms、--distraction-ms、--max-gap-ms、--min-score")
            render_monitor(args.monitor, args.output, **thresholds, yawn_thresholds=yawns or None,
                           annotations=args.annotations)
        else:
            if any(value is not None for value in thresholds.values()):
                parser.error("指定預警門檻時須提供 --monitor")
            render(args.source, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(args.output)


if __name__ == "__main__":
    main()
