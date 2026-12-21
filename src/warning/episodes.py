"""Locate side-view distraction intervals and first warnings in a monitor replay."""
import argparse
import hashlib
from itertools import tee
import json
from pathlib import Path

from ..distraction.demo import observations
from .replay import add_thresholds, preview
from .review import review_file


def episodes(rows, *, eye_ms, distraction_ms, max_gap_ms, min_score):
    """Group the existing timer's positive samples without extrapolating across gaps."""
    inputs, originals = tee(rows)
    warnings = preview(inputs, eye_ms=eye_ms, distraction_ms=distraction_ms,
                       max_gap_ms=max_gap_ms, min_score=min_score)
    active = None
    seen_reliable = False
    for warning, row in zip(warnings, originals, strict=True):
        channel = warning["distraction"]
        if channel is None:  # Only the front camera sampled this time.
            continue
        side = row["distraction"]
        time, state = channel["timestamp_ms"], channel["state"]
        if state != "unknown":
            seen_reliable = True
        if active is not None:
            reason = None
            if time - active["last_ms"] > max_gap_ms:
                reason = "gap"
            elif state == "unknown":
                reason = "low_confidence" if side["valid"] else "unreadable"
            elif state == "clear":
                reason = "clear"
            if reason:
                yield dict(active, end_reason=reason, next_sample_ms=time)
                active = None

        if state not in ("pending", "warning"):
            continue
        if active is None:
            active = dict(start_ms=time, warning_ms=None, samples=0, actions=[])
        active.update(last_ms=time, duration_ms=channel["elapsed_ms"])
        active["samples"] += 1
        if state == "warning" and active["warning_ms"] is None:
            active["warning_ms"] = time
        actions = active["actions"]
        if not actions or actions[-1]["class_id"] != side["class_id"]:
            actions.append(dict(timestamp_ms=time, class_id=side["class_id"], label=side["label"]))

    if not seen_reliable:
        raise ValueError("沒有達到信心門檻的有效側面取樣")
    if active is not None:
        yield dict(active, end_reason="end_of_stream", next_sample_ms=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Dual-view monitor JSONL")
    parser.add_argument("--annotations", type=Path, help="Manual side-view intervals on the monitor clock (JSON)")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report")
    add_thresholds(parser)
    args = parser.parse_args()
    thresholds = dict(eye_ms=args.eye_ms, distraction_ms=args.distraction_ms,
                      max_gap_ms=args.max_gap_ms, min_score=args.min_score)
    try:
        digest = hashlib.sha256() if args.annotations is not None else None
        data = list(episodes(observations(args.source, digest=digest), **thresholds))
        report = dict(thresholds=thresholds, warning_count=sum(e["warning_ms"] is not None for e in data),
                      episodes=data)
        if digest is not None:
            report["review"] = review_file(data, digest.hexdigest(), args.annotations)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
