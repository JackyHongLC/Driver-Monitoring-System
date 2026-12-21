"""Local-only web dashboard. Images are processed in memory and never logged."""
import argparse
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import logging
import mimetypes
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from .live import DriveSession, load_predictors, observe
from .monitor import load_front_predictor

ROOT = Path(__file__).parent / "ui" / "drive"
ASSETS = {"index.html", "app.css", "app.js", "sources.js", "road.png", "night.png", "driver.png"}
MAX_BODY = 4 * 1024 * 1024


def decode(sample):
    if not isinstance(sample, dict) or set(sample) != {"ms", "jpeg"}:
        raise ValueError("影像欄位不完整")
    ms, encoded = sample["ms"], sample["jpeg"]
    if type(ms) is not int or not 0 <= ms < 2**53:
        raise ValueError("時間無效")
    if encoded is None:
        return ms, None
    if not isinstance(encoded, str):
        raise ValueError("影像格式無效")
    raw = base64.b64decode(encoded, validate=True)
    try:
        with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
            if max(image.size) > 2048:
                raise ValueError("影像過大")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("無法讀取影像") from exc
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("影像不完整")
    # A covered camera can still supply valid JPEGs. Uniform frames contain
    # no evidence, even if the side classifier confidently predicts normal.
    low, high, *_ = cv2.minMaxLoc(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if low == high:
        return ms, None
    return ms, frame


class Dashboard:
    def __init__(self, fatigue, distraction, *, session_options=None):
        self.predictors = fatigue, distraction
        self.session_options = dict(session_options or {})
        self.sessions = OrderedDict()
        self.lock = Lock()
        self._worker = ThreadPoolExecutor(max_workers=1)

    def _process_on_worker(self, data):
        start = perf_counter()
        if not isinstance(data, dict) or set(data) - {"session", "front", "side"}:
            raise ValueError("資料無效")
        key = data.get("session")
        views = tuple(name for name in ("front", "side") if name in data)
        if not views or not isinstance(key, str) or not 1 <= len(key) <= 64:
            raise ValueError("缺少影像來源")
        # Both predictors and each timer stream are stateful. Serialize updates.
        with self.lock:
            front, side = (decode(data[name]) if name in views else None for name in ("front", "side"))
            row = observe(front, side, *self.predictors)
            previous = self.sessions.pop(key, None)
            session = previous[1] if previous and previous[0] == views else DriveSession(**self.session_options)
            result = session.update(row)
            self.sessions[key] = views, session
            if len(self.sessions) > 8:
                self.sessions.popitem(last=False)
        result["latency_ms"] = round((perf_counter() - start) * 1000, 1)
        return result

    def process(self, data):
        return self._worker.submit(self._process_on_worker, data).result()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_request(self, *args):
        pass  # No per-frame access log.

    def local(self):
        port = self.server.server_port
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def reply(self, body, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        try:
            self.wfile.write(body)
        except ConnectionError:
            pass  # Pause or page close cancelled an in-flight capture.

    def do_GET(self):
        if not self.local():
            return self.send_error(403)
        name = self.path.split("?", 1)[0][1:] or "index.html"
        if name not in ASSETS:
            return self.send_error(404)
        self.reply((ROOT / name).read_bytes(), mimetypes.guess_type(name)[0])

    def do_POST(self):
        if not self.local() or self.headers.get("Origin") != "http://" + self.headers["Host"]:
            return self.send_error(403)
        if self.path != "/frame":
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                return self.send_error(413)
            result = self.server.dashboard.process(json.loads(self.rfile.read(length)))
        except (ValueError, RecursionError):
            return self.send_error(400)
        except Exception:
            logging.exception("影像處理失敗")
            return self.send_error(500)
        self.reply(json.dumps(result).encode(), "application/json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fatigue", type=Path, default=Path("weights/best.pt"))
    parser.add_argument("--distraction", type=Path, default=Path("weights/distraction-sam-dd-20261211.pt"))
    parser.add_argument("--distraction-backend", choices=("classifier", "yolo-pose"), default="classifier")
    parser.add_argument("--pose-det", type=Path, default=Path("weights/yolo11n.pt"))
    parser.add_argument("--pose-model", type=Path, default=Path("weights/yolo11n-pose.pt"))
    parser.add_argument("--min-score", type=float, default=0.7)
    parser.add_argument("--eye-ms", type=int, default=1000)
    parser.add_argument("--distraction-ms", type=int, default=2000)
    parser.add_argument("--max-gap-ms", type=int, default=350)
    parser.add_argument("--min-yawn-ms", type=int, default=500)
    parser.add_argument("--separation-ms", type=int, default=400)
    parser.add_argument("--yawn-count", type=int, default=2)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda:0"), default="auto")
    args = parser.parse_args()
    import torch
    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    session_options = dict(
        eye_ms=args.eye_ms,
        distraction_ms=args.distraction_ms,
        max_gap_ms=args.max_gap_ms,
        min_score=args.min_score,
        min_yawn_ms=args.min_yawn_ms,
        separation_ms=args.separation_ms,
        min_count=args.yawn_count,
    )
    if args.distraction_backend == "yolo-pose":
        from .distraction.yolo_pose import load_yolo_pose_predictor

        fatigue_fn = load_front_predictor(args.fatigue, device=device)
        side_fn = load_yolo_pose_predictor(args.pose_det, args.pose_model, device=device)
    else:
        fatigue_fn, side_fn = load_predictors(args.fatigue, args.distraction, device=device)
    dashboard = Dashboard(fatigue_fn, side_fn, session_options=session_options)
    # Warm up CUDA kernels on the persistent worker thread before the first browser frame arrives.
    warmup = np.zeros((480, 640, 3), dtype=np.uint8)
    dashboard._worker.submit(lambda: (fatigue_fn(warmup, 0), side_fn(warmup, 0))).result()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.dashboard = dashboard
        print(
            f"行車守護 http://127.0.0.1:{server.server_port}/  "
            f"({device}, {args.distraction_backend}, min_score={args.min_score}, "
            f"distraction_ms={args.distraction_ms}, yawn_count={args.yawn_count})",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
