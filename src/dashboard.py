"""Local-only web dashboard. Only active drives save alert photos locally."""
import argparse
import sqlite3
import re
from .journal import Journal
from .warning.drive import WarningPolicy
from . import alert_audio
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
from .fatigue.adapter import with_mouth_zoom
from .monitor import load_front_predictor

ROOT = Path(__file__).parent / "ui" / "drive"
ASSETS = {"insights.js", "insights.css", "index.html", "app.css", "app.js", "sources.js", "check.js", "check.css",
          "road.png", "night.png", "driver.png"}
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
    def __init__(self, fatigue, distraction, *, session_options=None, journal=None, parallel=False, policy=None):
        self.policy = policy or WarningPolicy()
        self.journal = journal
        self.runtime = None
        self.session_options = dict(session_options or {})
        self.predictors = fatigue, distraction
        self.sessions = OrderedDict()
        self.lock = Lock()
        self._worker = ThreadPoolExecutor(max_workers=1)
        self._side = ThreadPoolExecutor(max_workers=1) if parallel else None

    def _process_on_worker(self, data, start, source):
        if not isinstance(data, dict) or set(data) - {"session", "front", "side"}:
            raise ValueError("資料無效")
        key = data.get("session")
        views = tuple(name for name in ("front", "side") if name in data)
        if not views or not isinstance(key, str) or not 1 <= len(key) <= 64:
            raise ValueError("缺少影像來源")
        key = (source, key)
        # Both predictors and each timer stream are stateful. Serialize updates.
        with self.lock:
            checks = {}

            def timed(view, predictor):
                def run(frame, ms):
                    before = perf_counter()
                    output = predictor(frame, ms)
                    elapsed = round((perf_counter() - before) * 1000, 1)
                    if view in views:
                        checks[view] = dict(valid=output["valid"], ms=elapsed if output["valid"] else None)
                    return output
                return run

            face_fn = timed("front", self.predictors[0])
            side_fn = timed("side", self.predictors[1])
            if self._side is not None and len(views) == 2:
                # Independent streams overlap only within a pair. The next pair
                # cannot enter either engine until both results have joined.
                def process_side():
                    sample = decode(data["side"])
                    return sample, side_fn(sample[1], sample[0])

                future = self._side.submit(process_side)
                try:
                    front = decode(data["front"])
                    face_result = face_fn(front[1], front[0])
                finally:
                    side, side_result = future.result()
                row = observe(front, side, lambda *_: face_result, lambda *_: side_result)
            else:
                front, side = (decode(data[name]) if name in views else None for name in ("front", "side"))
                row = observe(front, side, face_fn, side_fn)
            previous = self.sessions.pop(key, None)
            session = previous[1] if previous and previous[0] == views else DriveSession(
                policy=self.policy if source else None, **self.session_options)
            result = session.update(row)
            result["checks"] = checks
            if self.runtime:
                result["runtime"] = self.runtime
            result['boxes'] = {}
            for view, sample, field in [('front', front, 'fatigue'), ('side', side, 'distraction')]:
                if sample is None or sample[1] is None:
                    continue
                height, width = sample[1].shape[:2]
                result['boxes'][view] = [
                    dict(label=box['label'], rect=[v/d for v,d in zip(box['xyxy'], (width,height,width,height))])
                    for box in row[field].get('detections') or [] if box.get('xyxy')]
            if source and self.journal:
                if not hasattr(session, 'recording'):
                    session.recording = self.journal.session(source, self.session_options.get('max_gap_ms', 350))
                try:
                    session.recording.update(result, (front or side)[0],
                                             {'front': front and front[1], 'side': side and side[1]})
                except (sqlite3.Error, OSError, cv2.error):
                    logging.exception('無法保存行車紀錄')
                    result['storage_error'] = True
            self.sessions[key] = views, session
            if len(self.sessions) > 8:
                self.sessions.popitem(last=False)
        result["latency_ms"] = round((perf_counter() - start) * 1000, 1)
        return result

    def process(self, data, source=None):
        return self._worker.submit(self._process_on_worker, data, perf_counter(), source).result()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_error(self, fmt, *args):
        # Chromium leaves unused keep-alive sockets idle between drives.
        if fmt != "Request timed out: %r":
            super().log_error(fmt, *args)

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
        if name == "outputs":
            if self.headers.get('Sec-Fetch-Site') not in ('same-origin', 'none', None):
                return self.send_error(403)
            return self.reply(json.dumps(alert_audio.outputs()).encode(), 'application/json')
        if name == "drives" or re.fullmatch(r"(events|photo)/[a-f0-9]{32}", name):
            if self.headers.get('Sec-Fetch-Site') not in ('same-origin', 'none', None):
                return self.send_error(403)
            journal = self.server.dashboard.journal
            if name.startswith('photo/'):
                image = journal.read(photo=name.split('/')[1])
                return self.reply(image, 'image/jpeg') if image else self.send_error(404)
            rows = journal.read(drive=name.split('/')[1] if '/' in name else None)
            return self.reply(json.dumps(rows).encode(), 'application/json')
        if name not in ASSETS:
            return self.send_error(404)
        self.reply((ROOT / name).read_bytes(), mimetypes.guess_type(name)[0])

    def do_POST(self):
        if not self.local() or self.headers.get("Origin") != "http://" + self.headers["Host"]:
            return self.send_error(403)
        if self.path not in ("/frame", "/camera", "/video", "/sound"):
            return self.send_error(404)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                return self.send_error(413)
            payload = json.loads(self.rfile.read(length))
            if self.path == "/sound":
                return self.reply(json.dumps(alert_audio.play(payload)).encode(), 'application/json')
            result = (self.server.dashboard.process(payload) if self.path == '/frame'
                      else self.server.dashboard.process(payload, self.path[1:]))
        except (ValueError, RecursionError):
            return self.send_error(400)
        except Exception:
            logging.exception("影像處理失敗")
            return self.send_error(500)
        self.reply(json.dumps(result).encode(), "application/json")


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fatigue", type=Path, default=Path("weights/best.pt"))
    parser.add_argument("--distraction", type=Path)
    parser.add_argument("--distraction-backend", choices=("classifier", "yolo-pose"))
    parser.add_argument("--standard-trt", action="store_true", help="Use the original Ultralytics engine runner")
    parser.add_argument("--trt-dir", type=Path, help="Directory of three verified local FP16 engines")
    parser.add_argument("--pose-det", type=Path, default=Path("weights/yolo11n.pt"))
    parser.add_argument("--pose-model", type=Path, default=Path("weights/yolo11n-pose.pt"))
    parser.add_argument("--min-score", type=float)
    parser.add_argument("--yawn-score", type=float, help="Separate mouth threshold for the pose dashboard")
    parser.add_argument("--eye-ms", type=int, default=1000)
    parser.add_argument("--distraction-ms", type=int, default=2000)
    parser.add_argument("--max-gap-ms", type=int)
    parser.add_argument("--min-yawn-ms", type=int)
    parser.add_argument("--separation-ms", type=int)
    parser.add_argument("--yawn-count", type=int)
    parser.add_argument("--ratio-window-ms", type=int, default=30000)
    parser.add_argument("--ratio-min-ms", type=int, default=10000)
    parser.add_argument("--perclos-threshold", type=float, default=.20)
    parser.add_argument("--distraction-ratio", type=float, default=.30)
    parser.add_argument("--recovery-ms", type=int, default=1000)
    parser.add_argument("--missing-ms", type=int, default=2000)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda:0"), default="auto")
    args = parser.parse_args(argv)
    try:
        args.policy = WarningPolicy(window_ms=args.ratio_window_ms, minimum_ms=args.ratio_min_ms,
                                    perclos=args.perclos_threshold, distracted=args.distraction_ratio,
                                    recovery_ms=args.recovery_ms, missing_ms=args.missing_ms)
    except ValueError as exc:
        parser.error(str(exc))
    if args.distraction_backend == "yolo-pose" and args.distraction:
        parser.error("--distraction 僅適用於 classifier")
    if not args.distraction_backend:
        args.distraction_backend = "classifier" if args.distraction else "yolo-pose"
    pose = args.distraction_backend == "yolo-pose"
    if args.trt_dir:
        if not pose or args.device == 'cpu':
            parser.error("--trt-dir 需要 CUDA 與 yolo-pose")
        from .drive_trt import dashboard_engines
        engines = dashboard_engines(args.trt_dir)
        args.fatigue = engines['front']
        args.pose_det = engines['objects']
        args.pose_model = engines['skeleton']
        args.device = 'cuda:0'
    if args.yawn_score is not None and (not pose or not 0 < args.yawn_score <= 1):
        parser.error("--yawn-score 只適用於骨架模式，須大於 0 且不超過 1")
    if not pose and not args.distraction:
        args.distraction = Path("weights/distraction-sam-dd-20261211.pt")
    for key, default in dict(min_score=.38 if pose else .7, max_gap_ms=600 if pose else 350,
                             min_yawn_ms=350 if pose else 500, separation_ms=300 if pose else 400,
                             yawn_count=1 if pose else 2).items():
        if getattr(args, key) is None:
            setattr(args, key, default)
    return args


def main():
    args = parse_options()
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

        yawn_score = args.yawn_score or min(.23, args.min_score)
        session_options["yawn_score"] = yawn_score
        if args.trt_dir and not args.standard_trt:
            from functools import partial
            from .distraction.yolo_pose import YoloPoseDistraction
            from .fast_yolo import FastYOLO
            from .fatigue.adapter import predict_frame
            from .fatigue.deploy import verify
            cv2.setNumThreads(1)
            verify(args.fatigue)
            front = partial(predict_frame, FastYOLO(args.fatigue, task="detect"), yawn_floor=yawn_score)
            side_fn = YoloPoseDistraction(args.pose_det, args.pose_model, model_factory=FastYOLO).predict_frame
        else:
            front = load_front_predictor(args.fatigue, device=device, yawn_floor=yawn_score)
            side_fn = load_yolo_pose_predictor(args.pose_det, args.pose_model, device=device)
        fatigue_fn = with_mouth_zoom(front, args.min_score, yawn_score)
    else:
        fatigue_fn, side_fn = load_predictors(args.fatigue, args.distraction, device=device)
    dashboard = Dashboard(fatigue_fn, side_fn, session_options=session_options,
                          journal=Journal(Path("results/drives.sqlite3")),
                          policy=args.policy, parallel=bool(args.trt_dir and not args.standard_trt))
    if args.trt_dir:
        dashboard.runtime = 'TensorRT FP16'
    elif args.distraction_backend == 'yolo-pose' and all(
            p.suffix.lower() == '.pt' for p in (args.fatigue, args.pose_det, args.pose_model)):
        dashboard.runtime = 'PyTorch'
    # Warm up CUDA kernels on the persistent worker thread before the first browser frame arrives.
    warmup = np.zeros((480, 640, 3), dtype=np.uint8)
    dashboard._worker.submit(lambda: (fatigue_fn(warmup, 0), side_fn(warmup, 0))).result()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.dashboard = dashboard
        print(
            f"行車守護 http://127.0.0.1:{server.server_port}/  "
            f"({device}, {args.distraction_backend}, trt={bool(args.trt_dir)}, fast={bool(args.trt_dir and not args.standard_trt)}, min_score={args.min_score}, "
            f"distraction_ms={args.distraction_ms}, yawn_count={args.yawn_count})",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            dashboard._worker.submit(dashboard.journal.close_writer).result()
            dashboard._worker.shutdown()
            if dashboard._side is not None:
                dashboard._side.shutdown()


if __name__ == "__main__":
    main()
