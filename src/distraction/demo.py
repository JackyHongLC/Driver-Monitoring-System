"""Make an offline, single-file walkthrough of distraction observations."""
import argparse
import json
import math
from pathlib import Path

from .deployment import PROFILES


EXAMPLES = Path(__file__).resolve().parents[2] / "docs" / "distraction-examples.json"


def observations(source, *, digest=None):
    if source is None:
        yield from json.loads(EXAMPLES.read_text(encoding="utf-8"))
        return
    # Preserve line endings and the optional BOM when hashing the exact input we replay.
    with source.open(encoding="utf-8", newline="") as stream:
        for number, line in enumerate(stream, 1):
            if digest is not None:
                digest.update(line.encode("utf-8"))
            if number == 1:
                line = line.removeprefix("\ufeff")
            try:
                yield json.loads(line)
            except ValueError as error:
                raise ValueError(f"第 {number} 行不是有效的 JSON") from error


def score(value):
    return type(value) in (int, float) and 0 <= value <= 1


def prepare(rows, *, example):
    # Only carry timestamps and validated scores into the HTML. Derive labels locally.
    frames = []
    profile = None
    previous = -1
    for number, row in enumerate(rows, 1):
        prefix = f"第 {number} 筆"
        if not isinstance(row, dict) or type(row.get("valid")) is not bool:
            raise ValueError(prefix + "缺少有效的 valid 旗標")
        time = row.get("timestamp_ms")
        if type(time) is not int or not previous < time <= 2**53 - 1:
            raise ValueError(prefix + "需要遞增的非負整數毫秒")
        previous = time
        if not row["valid"]:
            if any(key not in row or row[key] is not None
                   for key in ("class_id", "label", "confidence", "probabilities")):
                raise ValueError(prefix + "無效觀測的分類欄位應為 null")
            frames.append([time, None])
            continue

        probabilities = row.get("probabilities")
        if not isinstance(probabilities, dict):
            raise ValueError(prefix + "缺少類別分數")
        current = next((name for name, (codes, _) in PROFILES.items()
                        if probabilities.keys() == set(codes)), None)
        if current is None or profile not in (None, current):
            raise ValueError(prefix + "類別表不完整或與前面不同")
        profile = current
        codes, labels = PROFILES[profile]
        values = [probabilities[code] for code in codes]
        if not all(map(score, values)) or not math.isclose(sum(values), 1, abs_tol=1e-5):
            raise ValueError(prefix + "類別分數或總和無效")
        best = values.index(max(values))
        confidence = row.get("confidence")
        if (row.get("class_id") != codes[best] or row.get("label") != labels[best]
                or not score(confidence) or not math.isclose(confidence, values[best], abs_tol=1e-6)):
            raise ValueError(prefix + "最高分類、名稱或分數不一致")
        frames.append([time, values])
    if not frames:
        raise ValueError("沒有可展示的觀測")
    codes, labels = PROFILES[profile] if profile else ((), ())
    return dict(example=example, profile=profile, codes=codes, labels=labels, frames=frames)


def render(source, output):
    data = prepare(observations(source), example=source is None)
    template = Path(__file__).with_name("demo.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(template.replace("/* OBSERVATIONS */", payload))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, help="Replay JSONL. Omit for the synthetic example.")
    parser.add_argument("--output", required=True, type=Path, help="New local HTML file")
    args = parser.parse_args()
    try:
        render(args.source, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(args.output)


if __name__ == "__main__":
    main()
