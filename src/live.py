"""Run a bounded dual-camera warning trial. Optionally save observations without images."""
import argparse
from collections import deque
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import sys
from time import monotonic_ns, perf_counter_ns

import cv2
import numpy as np

from .cameras import check_sampling, open_pair, read_pair
from .monitor import load_predictors, observe
from .ui.display import window
from .ui.warnings import split_display, yawn_options
from .warning.onsets import WarningOnsets
from .warning.drive import DriveWarnings
from .warning.replay import add_thresholds, preview, validate_thresholds
from .warning.yawns import add_yawn_thresholds


def latency_summary(delays):
    """Report host-side delay only for frames that were actually decoded."""
    if not delays:
        return dict(samples=0, p50=None, p95=None, max=None)
    median, p95 = np.percentile(delays, [50, 95]).tolist()
    return dict(samples=len(delays), p50=median, p95=round(p95, 2), max=max(delays))


def cadence(times, readable, max_gap_ms, delays):
    """Measure successive grab attempts, including failures, on one camera clock."""
    intervals = [b - a for a, b in zip(times, times[1:])]
    return dict(readable=readable, max_interval_ms=max(intervals, default=None),
                p95_interval_ms=float(np.percentile(intervals, 95)) if intervals else None,
                over_gap=sum(gap > max_gap_ms for gap in intervals),
                grab_to_decision_ms=latency_summary(delays))


class TrialTiming:
    """Collect timestamps and counts only. One sample may produce two warning rows."""

    def __init__(self):
        self.front = []
        self.side = []
        self.front_delays = []
        self.side_delays = []
        self.last_decision = -1
        self.front_readable = self.side_readable = self.both_valid = self.over_tolerance = 0

    def record(self, ft, st, front_ok, side_ok, paired):
        self.front.append(ft)
        self.side.append(st)
        self.front_grab = ft if front_ok else None
        self.side_grab = st if side_ok else None
        self.front_readable += front_ok
        self.side_readable += side_ok
        self.both_valid += paired and front_ok and side_ok
        self.over_tolerance += not paired

    def decision(self, warning, ready_ms):
        # Both grabs precede even the first row of a split attempt. A placeholder
        # has no decision, whereas a readable but ambiguous frame still has one.
        if ready_ms < self.side[-1] or ready_ms < self.last_decision:
            raise ValueError("預警時間早於取像或上一筆預警，請檢查主機時鐘")
        self.last_decision = ready_ms
        if warning["closed_eye"] is not None and self.front_grab is not None:
            self.front_delays.append(ready_ms - self.front_grab)
        if warning["distraction"] is not None and self.side_grab is not None:
            self.side_delays.append(ready_ms - self.side_grab)

    def summary(self, rows, elapsed_ns, tolerance_ms, max_gap_ms):
        count = len(self.front)
        return dict(samples=count, both_valid=self.both_valid, rows=rows,
                    tolerance_ms=tolerance_ms, over_tolerance=self.over_tolerance,
                    max_gap_ms=max_gap_ms, elapsed_ms=elapsed_ns / 1e6,
                    attempts_per_second=count * 1e9 / elapsed_ns if elapsed_ns else None,
                    valid_pairs_per_second=self.both_valid * 1e9 / elapsed_ns if elapsed_ns else None,
                    front=cadence(self.front, self.front_readable, max_gap_ms, self.front_delays),
                    side=cadence(self.side, self.side_readable, max_gap_ms, self.side_delays))


def observations(front, side, *, samples, tolerance_ms, fatigue, distraction, timing=None):
    """Use host grab times relative to the first front grab. Never reuse a frame."""
    check_sampling(samples, tolerance_ms)
    previous = -1
    for index in range(samples):
        (ft, face), (st, body) = read_pair(front, side)
        if not previous < ft <= st:
            raise ValueError("取像時間未遞增，請檢查裝置與主機時鐘")
        previous = st
        if index == 0:
            origin = ft
        a, b = (ft - origin, face), (st - origin, body)
        paired = st - ft <= tolerance_ms
        if timing is not None:
            timing.record(ft, st, face is not None, body is not None, paired)
        if paired:
            yield observe(a, b, fatigue, distraction)
        else:
            yield observe(a, None, fatigue, distraction)
            yield observe(None, b, fatigue, distraction)


@contextmanager
def trial_outputs(output, monitor_output):
    """Keep both logs only after every stream has closed successfully."""
    with ExitStack() as rollback:
        with ExitStack() as files:
            def create(path):
                path.parent.mkdir(parents=True, exist_ok=True)
                stream = files.enter_context(path.open("x", encoding="utf-8"))
                rollback.callback(path.unlink, missing_ok=True)
                return stream

            yield create(output), create(monitor_output) if monitor_output is not None else None
        rollback.pop_all()


def record_observations(rows, stream):
    """Pass each observation on to the timers without another capture or prediction."""
    for row in rows:
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream, flush=True)
        yield row


class DriveSession:
    """Feed one browser capture at a time through the CLI's continuous timers."""

    def __init__(self, *, eye_ms=1000, distraction_ms=2000, max_gap_ms=350,
                 min_score=0.7, min_yawn_ms=500, separation_ms=400,
                 window_ms=30000, min_count=2, yawn_score=None, policy=None):
        self.drive_warnings = DriveWarnings(policy, max_gap_ms) if policy else None
        thresholds = dict(eye_ms=eye_ms, distraction_ms=distraction_ms,
                          max_gap_ms=max_gap_ms, min_score=min_score)
        yawns = dict(min_yawn_ms=min_yawn_ms, separation_ms=separation_ms,
                     window_ms=window_ms, min_count=min_count, bridge_ms=320, yawn_score=yawn_score)
        self.pending = deque()
        self.limits = dict(eye_ms=eye_ms, distraction_ms=distraction_ms,
                           window_ms=window_ms, min_count=min_count, min_yawn_ms=min_yawn_ms)
        self.single_yawn = min_count == 1
        rows, self.fields = split_display(iter(self.pending.popleft, None), thresholds, yawns)
        self.warnings = preview(rows, **thresholds)

    def update(self, row):
        self.pending.append(row)
        warning = next(self.warnings)
        fields = next(self.fields)
        eye = warning["closed_eye"]
        side = warning["distraction"]
        mouth = fields["yawn"]
        alerts = []
        if eye and eye["state"] == "warning":
            alerts.append("eyes")
        if (mouth and mouth["frequent"] and mouth["state"] != "unknown"
                and (not self.single_yawn or mouth["state"] in ("counted", "held"))):
            alerts.append("yawn")
        behavior = "未啟用"
        if side:
            action = fields["action"]
            behavior = "無法判讀" if side["state"] == "unknown" else action["label"]
            if side["state"] != "unknown" and action["class_id"] in ("sam2", "sam3", "c2", "c4"):
                behavior = "講電話"
            if side["state"] == "warning":
                phone = action["class_id"] in {"sam2", "sam3", "sam4", "sam5", "c1", "c2", "c3", "c4"}
                alerts.append("phone" if phone else "distraction")
        eyes = {"unknown": "無法判讀", "clear": "睜眼", "pending": "閉眼", "warning": "持續閉眼"}
        mouths = {"unknown": "無法判讀", "idle": "未見", "separating": "未見",
                  "pending": "疑似", "held": "打哈欠", "counted": "打哈欠"}
        data = dict(eye=eyes[eye["state"]] if eye else "未啟用",
                    mouth=mouths[mouth["state"]] if mouth else "未啟用",
                    behavior=behavior, alerts=alerts,
                    progress=dict(eye_ms=eye and eye["elapsed_ms"],
                                  distraction_ms=side and side["elapsed_ms"],
                                  yawns=mouth and mouth["count"], limits=self.limits))
        if self.drive_warnings:
            self.drive_warnings.apply(data, warning)
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("front", "side", "samples", "tolerance-ms"):
        parser.add_argument("--" + name, type=int, required=True)
    for name in ("fatigue", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--distraction", type=Path, required=True,
                        help="Side-view checkpoint, ONNX or local TensorRT engine with manifest")
    parser.add_argument("--monitor-output", type=Path, help="Also save dual-view observation JSONL for replay.")
    add_thresholds(parser)
    add_yawn_thresholds(parser.add_argument_group("Optional yawn count with --display (provide all four)"),
                        required=False)
    parser.add_argument("--display", action="store_true", help="Show warnings and side actions. Press Q or Esc to finish.")
    parser.add_argument("--bell", action="store_true", help="Request a terminal bell on each new warning row.")
    args = parser.parse_args()
    thresholds = dict(eye_ms=args.eye_ms, distraction_ms=args.distraction_ms,
                      max_gap_ms=args.max_gap_ms, min_score=args.min_score)
    try:
        check_sampling(args.samples, args.tolerance_ms)
        validate_thresholds(**thresholds)
        yawns = yawn_options(args)
        if yawns and not args.display:
            raise ValueError("即時哈欠計次須搭配 --display")
        if args.monitor_output is not None and args.monitor_output.resolve() == args.output.resolve():
            raise ValueError("預警與雙路觀測須指定不同的輸出檔")
        for path in (args.output, args.monitor_output):
            if path is not None and path.exists():
                raise FileExistsError(path)
        fatigue, distraction = load_predictors(args.fatigue, args.distraction)
        with trial_outputs(args.output, args.monitor_output) as (stream, monitor):
            with window(args.display) as show, open_pair(args.front, args.side) as (front, side):
                timing = TrialTiming()
                capture = observations(front, side, samples=args.samples, tolerance_ms=args.tolerance_ms,
                                       fatigue=fatigue, distraction=distraction, timing=timing)
                if monitor is not None:
                    capture = record_observations(capture, monitor)
                if args.display:
                    capture, fields = split_display(capture, thresholds, yawns)
                rows = 0
                stop = False
                onsets = WarningOnsets()
                bell = args.bell and sys.stderr.isatty()
                bell_requests = 0
                start = perf_counter_ns()
                for warning in preview(capture, **thresholds):
                    timing.decision(warning, monotonic_ns() // 1_000_000)
                    line = json.dumps(warning, allow_nan=False)
                    print(line, file=stream, flush=True)
                    print(line, flush=True)
                    rows += 1
                    if onsets.update(warning) and bell and not stop:
                        print("\a", end="", file=sys.stderr, flush=True)
                        bell_requests += 1
                    if args.display and not stop:
                        stop = not show(warning, **next(fields))
                    # The side row finishes a split attempt. Save it before closing.
                    if stop and warning["distraction"] is not None:
                        break
                summary = timing.summary(rows, perf_counter_ns() - start, args.tolerance_ms, args.max_gap_ms)
                summary.update(display=args.display, stopped_by_user=stop, warning_starts=onsets.counts,
                               bell_requested=args.bell, bell_requests=bell_requests)
                if monitor is not None:
                    summary["monitor_thresholds"] = thresholds
                if yawns:
                    summary["yawn_thresholds"] = yawns
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, cv2.error) as error:
        parser.error(str(error))
    if bell_requests:
        print(file=sys.stderr)
    print(json.dumps(summary), file=sys.stderr)
    return 0 if summary["both_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
