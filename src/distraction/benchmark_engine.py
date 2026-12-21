"""Measure batch-one TensorRT throughput and latency on a fixed local input."""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
from tempfile import TemporaryDirectory

from .compare_engine import load_reference, read_input
from .deployment import sha256
from .jetson import inspect_environment


def distribution(values):
    ordered = sorted(values)

    def percentile(p):
        position = (len(ordered) - 1) * p / 100
        low, high = math.floor(position), math.ceil(position)
        return ordered[low] + (ordered[high] - ordered[low]) * (position - low)

    return {"mean": statistics.fmean(ordered), "p50": percentile(50),
            "p95": percentile(95), "p99": percentile(99), "max": ordered[-1]}


def summarize(trace, warmup_ms):
    # trtexec exports only measured queries. Transfers can overlap other queries.
    if not isinstance(trace, list) or not trace:
        raise ValueError("沒有可用的 trtexec 計時紀錄")
    metrics = ("computeMs", "latencyMs", "h2dMs", "d2hMs")
    fields = (*metrics, "startH2dMs", "startComputeMs", "endD2hMs")
    previous = None
    for index, row in enumerate(trace):
        if not isinstance(row, dict) or any(
                type(row.get(k)) not in (int, float) or not math.isfinite(row[k]) or row[k] < 0
                for k in fields):
            raise ValueError(f"第 {index + 1} 筆時間缺漏或數值無效")
        start = row["startComputeMs"]
        if previous and any(row[k] < previous[k] for k in ("startH2dMs", "startComputeMs", "endD2hMs")):
            raise ValueError(f"第 {index + 1} 筆時間倒退")
        # The JSON writer rounds each duration independently.
        latency = row["h2dMs"] + row["computeMs"] + row["d2hMs"]
        if (start < warmup_ms
                or not row["startH2dMs"] <= start <= row["endD2hMs"]
                or row["computeMs"] <= 0 or not math.isclose(row["latencyMs"], latency, rel_tol=2e-5)):
            raise ValueError(f"第 {index + 1} 筆時間順序、暖機或延遲不符")
        previous = row

    elapsed = trace[-1]["endD2hMs"] - trace[0]["startH2dMs"]
    if elapsed <= 0:
        raise ValueError("量測區間必須大於零")
    return {"count": len(trace), "elapsed_ms": elapsed, "engine_fps": len(trace) * 1000 / elapsed,
            "timings_ms": {k: distribution(row[k] for row in trace) for k in metrics}}


def benchmark(engine, bundle, output, warmup_ms, seconds):
    if warmup_ms <= 0 or seconds <= 0:
        raise ValueError("暖機毫秒與量測秒數必須大於零")
    engine = engine.resolve()
    receipt, samples, reference_hash = load_reference(engine, bundle)
    spec = receipt["source"]
    payload = read_input(bundle, 0, samples[0], spec)
    environment = inspect_environment()
    binary = environment["trtexec"].get("binary")
    if not binary:
        raise ValueError("找不到可執行的 trtexec")

    output.mkdir(parents=True, exist_ok=False)
    log = output / "trtexec.log"
    trace = output / "times.json"
    options = [f"--loadInputs={spec['input']['name']}:input.f32", f"--warmUp={warmup_ms}",
               f"--duration={seconds}", "--iterations=1", "--exportTimes=../times.json"]
    with TemporaryDirectory(dir=output) as tmp:
        (Path(tmp) / "input.f32").write_bytes(payload)
        command = [str(Path(binary).resolve()), f"--loadEngine={engine}", *options]
        with log.open("xb") as stream:
            result = subprocess.run(command, cwd=tmp, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise ValueError(f"trtexec 回傳 {result.returncode}，請查看 {log}")

    if sha256(engine) != receipt["engine_sha256"]:
        raise ValueError("量測期間引擎檔已變更")
    metrics = summarize(json.loads(trace.read_text(encoding="utf-8")), warmup_ms)
    report = {
        "scope": "trtexec_single_input", "batch_size": 1, "profile": spec["profile"],
        "engine_sha256": receipt["engine_sha256"], "onnx_sha256": spec["onnx_sha256"],
        "reference_sha256": reference_hash, "input_sha256": samples[0]["input_sha256"],
        "trace_sha256": sha256(trace), "environment_check": environment, "options": options,
        **metrics,
    }
    data = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    (output / "summary.json").write_text(data + "\n", encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path, help="Trusted local engine with its build receipt")
    parser.add_argument("bundle", type=Path, help="Desktop bundle containing 000000.f32")
    parser.add_argument("--output", required=True, type=Path, help="New local results directory")
    parser.add_argument("--warmup-ms", type=int, default=1000)
    parser.add_argument("--seconds", type=int, default=10)
    args = parser.parse_args()
    try:
        result = benchmark(args.engine, args.bundle, args.output, args.warmup_ms, args.seconds)
    except (OSError, ValueError, TypeError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
