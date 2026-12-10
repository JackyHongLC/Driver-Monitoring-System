"""Run a bounded dual-camera warning trial. Only warning records are saved."""
import argparse
import json
from pathlib import Path
import sys

import cv2

from .cameras import check_sampling, open_pair, read_pair
from .monitor import load_predictors, observe
from .warning.replay import add_thresholds, preview, validate_thresholds


def observations(front, side, *, samples, tolerance_ms, fatigue, distraction):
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
        if st - ft <= tolerance_ms:
            yield observe(a, b, fatigue, distraction)
        else:
            yield observe(a, None, fatigue, distraction)
            yield observe(None, b, fatigue, distraction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("front", "side", "samples", "tolerance-ms"):
        parser.add_argument("--" + name, type=int, required=True)
    for name in ("fatigue", "distraction", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    add_thresholds(parser)
    args = parser.parse_args()
    thresholds = dict(eye_ms=args.eye_ms, distraction_ms=args.distraction_ms,
                      max_gap_ms=args.max_gap_ms, min_score=args.min_score)
    try:
        check_sampling(args.samples, args.tolerance_ms)
        validate_thresholds(**thresholds)
        if args.output.exists():
            raise FileExistsError(args.output)
        fatigue, distraction = load_predictors(args.fatigue, args.distraction)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        stream = args.output.open("x", encoding="utf-8")
        try:
            with stream, open_pair(args.front, args.side) as (front, side):
                summary = dict(samples=args.samples, both_valid=0, rows=0)

                def capture():
                    for row in observations(front, side, samples=args.samples, tolerance_ms=args.tolerance_ms,
                                            fatigue=fatigue, distraction=distraction):
                        if row["fatigue"]["valid"] and row["distraction"]["valid"]:
                            summary["both_valid"] += 1
                        yield row

                for warning in preview(capture(), **thresholds):
                    line = json.dumps(warning, allow_nan=False)
                    print(line, file=stream, flush=True)
                    print(line, flush=True)
                    summary["rows"] += 1
        except BaseException:
            args.output.unlink(missing_ok=True)
            raise
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, cv2.error) as error:
        parser.error(str(error))
    print(json.dumps(summary), file=sys.stderr)
    return 0 if summary["both_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
