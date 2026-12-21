"""Count sustained front-view yawn candidates from a dual-view monitor recording."""
import argparse
from collections import deque
from pathlib import Path

from ..distraction.demo import observations, score
from .replay import signals, write_rows


def analyze(rows, *, min_yawn_ms, separation_ms, max_gap_ms, window_ms, min_count, min_score,
            aligned=False, bridge_ms=0, yawn_score=None):
    """Optionally keep side-only rows as empty slots for a synchronized display."""
    limits = (min_yawn_ms, separation_ms, max_gap_ms, window_ms, min_count)
    if not all(type(v) is int and v > 0 for v in limits) or not score(min_score):
        raise ValueError("時間與次數須為正整數，分數須在 0 到 1 之間")
    events = deque()
    previous = evidence = start = None
    pending_start = last_positive = None
    missed = False
    counted = False
    for _, front, _ in signals(rows, min_score, yawn_score=yawn_score):
        if front is None:
            if aligned:
                yield None
            continue
        time, closed, yawning = front
        gap = previous is None or time - previous > max_gap_ms
        if gap or evidence != yawning:
            start = time
        # Web only: tolerate one missed mouth box while eyes remain visible.
        # Never count on a miss, across unreadable frames, or during separation.
        if bridge_ms and not counted:
            if gap or yawning is None:
                pending_start = last_positive = None
                missed = False
            if yawning:
                if missed and time - last_positive <= bridge_ms:
                    start = pending_start
                pending_start, last_positive, missed = start, time, False
            elif closed is not None and last_positive is not None and not missed:
                missed = True
            else:
                pending_start = last_positive = None
                missed = False
        else:
            pending_start = last_positive = None
            missed = False
        previous, evidence = time, yawning
        while events and events[0] <= time - window_ms:
            events.popleft()

        # A gap breaks continuity but cannot prove that a counted yawn ended.
        new_event = False
        if yawning is None:
            state = "unknown"
        elif not yawning:
            if time - start >= separation_ms:
                counted = False
            state = "separating" if counted else "idle"
        elif counted:
            state = "held"
        elif time - start >= min_yawn_ms:
            events.append(time)
            counted = new_event = True
            state = "counted"
        else:
            state = "pending"
        yield dict(timestamp_ms=time, state=state, new_event=new_event,
                   count=len(events), frequent=len(events) >= min_count)
    if previous is None and not aligned:
        raise ValueError("沒有正面取樣可供分析")


def add_yawn_thresholds(parser, *, required=True):
    for key in ("min-yawn-ms", "separation-ms", "window-ms", "min-count"):
        parser.add_argument("--" + key, type=int, required=required)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Dual-view monitor JSONL")
    parser.add_argument("--output", type=Path, required=True)
    add_yawn_thresholds(parser)
    parser.add_argument("--max-gap-ms", type=int, required=True)
    parser.add_argument("--min-score", type=float, required=True)
    args = parser.parse_args()
    try:
        rows = analyze(observations(args.source), min_yawn_ms=args.min_yawn_ms,
                       separation_ms=args.separation_ms, max_gap_ms=args.max_gap_ms,
                       window_ms=args.window_ms, min_count=args.min_count, min_score=args.min_score)
        write_rows(rows, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
