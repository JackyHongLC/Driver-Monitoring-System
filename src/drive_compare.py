"""Compare two dashboard servers, keeping the exact USB JPEG pairs in memory."""
import argparse
import base64
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from uuid import uuid4

import cv2
import numpy as np


def jpeg(frame):
    ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
    if not ok:
        raise RuntimeError("JPEG 編碼失敗")
    return base64.b64encode(buf).decode()


def sample(views):
    cameras = []
    try:
        for index in views:
            camera = cv2.VideoCapture(index, cv2.CAP_V4L2)
            cameras.append(camera)
            if not camera.isOpened():
                raise RuntimeError(f"無法開啟裝置 {index}")
            camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        pairs = []
        for i in range(40):
            if not all(c.grab() for c in cameras):
                raise RuntimeError("取像失敗")
            frames = [c.retrieve()[1] for c in cameras]
            if any(frame is None for frame in frames):
                raise RuntimeError("解碼失敗")
            if i >= 10:
                pairs.append(tuple(map(jpeg, frames)))
            time.sleep(.075)
        return pairs
    finally:
        for camera in cameras:
            camera.release()


def measure(url, pairs, runtime):
    key = uuid4().hex
    bodies = []
    for i, (front, side) in enumerate(pairs[-10:] + pairs * 3):
        body = dict(session=key, front=dict(ms=i * 150, jpeg=front), side=dict(ms=i * 150, jpeg=side))
        bodies.append(json.dumps(body).encode())
    times, responses = [], []
    for i, body in enumerate(bodies):
        start = time.perf_counter()
        req = Request(url + '/frame', body, {'Origin': url, 'Content-Type': 'application/json'})
        with urlopen(req, timeout=30) as response:
            result = json.load(response)
        elapsed = (time.perf_counter() - start) * 1000
        if result.get("runtime") != runtime:
            raise ValueError(f"預期 {runtime}，請確認目前啟動的後端")
        if not all(result['checks'][v]['valid'] for v in ('front', 'side')):
            raise ValueError(f"第 {i} 組缺少有效影像")
        if i >= 10:
            times.append(elapsed)
            responses.append(result)
    metrics = dict(
        count=len(times), pairs_per_sec=1000 / np.mean(times),
        rounds=[1000 / np.mean(times[i:i+30]) for i in range(0, 90, 30)],
        http_ms=np.percentile(times, [50, 95]).tolist(),
        server_ms=np.percentile([r['latency_ms'] for r in responses], [50, 95]).tolist(),
        views_ms={v: np.percentile([r['checks'][v]['ms'] for r in responses], [50, 95]).tolist()
                  for v in ('front', 'side')})
    return metrics, responses


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--front', type=int, required=True)
    cli.add_argument('--side', type=int, required=True)
    cli.add_argument('--port', type=int, default=8765)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if args.front == args.side or args.output.exists():
        cli.error("請指定不同裝置與新報告檔名")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    pairs = sample((args.front, args.side))
    url = f'http://127.0.0.1:{args.port}'
    baseline, first = measure(url, pairs, 'PyTorch')
    print('PyTorch', baseline, flush=True)
    input("在另一終端機停止 PyTorch 服務，啟動同埠 TensorRT 面板，暖機完成後按 Enter。")
    candidate, second = measure(url, pairs, 'TensorRT FP16')
    agreement = {k: sum(a[k] == b[k] for a, b in zip(first, second))
                 for k in ('eye', 'mouth', 'behavior', 'alerts')}
    report = dict(torch=baseline, tensorrt=candidate, agreement=agreement,
                  speedup=candidate['pairs_per_sec'] / baseline['pairs_per_sec'])
    with args.output.open('x', encoding='utf8') as out:
        json.dump(report, out, indent=2)
    print(report)


if __name__ == '__main__':
    main()
