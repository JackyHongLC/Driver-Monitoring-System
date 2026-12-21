"""Time sequential dual-view HTTP requests to a running local dashboard."""
import argparse
import base64
from io import BytesIO
import json
from math import ceil
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen
from uuid import uuid4

from PIL import Image


def probe(port, count):
    asset = Path(__file__).parent / "ui/drive/driver.png"
    with Image.open(asset) as image:
        image.thumbnail((640, 480))
        encoded = BytesIO()
        image.convert("RGB").save(encoded, format="JPEG", quality=85)
    jpeg = base64.b64encode(encoded.getvalue()).decode("ascii")
    origin = f"http://127.0.0.1:{port}"
    session = uuid4().hex
    durations = []
    start = perf_counter()
    for index in range(count + 1):
        before = perf_counter()
        sample = {"ms": int((before - start) * 1000), "jpeg": jpeg}
        body = json.dumps(dict(session=session, front=sample, side=sample)).encode()
        request = Request(origin + "/frame", data=body,
                          headers={"Origin": origin, "Content-Type": "application/json"})
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
        if not all(key in result for key in ("eye", "behavior", "alerts", "latency_ms")):
            raise ValueError("服務回應缺少雙路判讀欄位")
        if index:  # Exclude the first request from timing.
            durations.append((perf_counter() - before) * 1000)
    return {"pairs": count, "pairs_per_second": round(count * 1000 / sum(durations), 2),
            "http_p95_ms": round(sorted(durations)[ceil(0.95 * count) - 1], 1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--pairs", type=int, default=30)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs 必須大於零")
    print(json.dumps(probe(args.port, args.pairs), indent=2))
