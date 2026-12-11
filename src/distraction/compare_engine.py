"""Replay the exact desktop input tensors through a trusted local TensorRT engine."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .deployment import verify_engine
from .jetson import inspect_environment


def scores(values, count):
    if (not isinstance(values, list) or len(values) != count
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
        raise ValueError("分類分數數量或數值不符")
    return values


def softmax(values):
    peak = max(values)
    weights = [math.exp(x - peak) for x in values]
    total = sum(weights)
    return [x / total for x in weights]


def differences(left, right):
    return {
        "max_logit_diff": max(abs(a - b) for a, b in zip(left, right)),
        "max_probability_diff": max(abs(a - b) for a, b in zip(softmax(left), softmax(right))),
    }


def summary(rows, matches):
    return {
        "top1_matches": matches,
        "max_logit_diff": max(row["max_logit_diff"] for row in rows),
        "max_probability_diff": max(row["max_probability_diff"] for row in rows),
    }


def run_sample(binary, engine, payload, spec):
    # Fixed local filenames keep trtexec's input parser independent of the user's paths.
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "input.f32").write_bytes(payload)
        command = [binary, f"--loadEngine={engine}", f"--loadInputs={spec['input']['name']}:input.f32",
                   "--exportOutput=output.json", "--warmUp=0", "--duration=0", "--iterations=1"]
        result = subprocess.run(command, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
        if result.returncode:
            raise ValueError(f"trtexec 回傳 {result.returncode}\n{result.stdout[-1200:]}")
        outputs = json.loads((folder / "output.json").read_text(encoding="utf-8"))
    expected = spec["output"]
    shape = expected["shape"]
    shapes = ("x".join(map(str, shape)), str(tuple(shape)), shape)
    if (not isinstance(outputs, list) or len(outputs) != 1 or not isinstance(outputs[0], dict)
            or outputs[0].get("name") != expected["name"] or outputs[0].get("dimensions") not in shapes):
        raise ValueError("trtexec 輸出名稱或形狀不符")
    return scores(outputs[0].get("values"), len(spec["codes"]))


def load_reference(engine, bundle):
    receipt = verify_engine(engine)
    raw = (bundle / "reference.json").read_bytes()
    reference = json.loads(raw)
    spec = receipt["source"]
    if not isinstance(reference, dict) or any(reference.get(key) != spec[key]
                                              for key in ("profile", "onnx_sha256", "codes")):
        raise ValueError("引擎來源或類別與電腦端不符")
    samples = reference.get("samples")
    if (reference.get("passed") is not True or not isinstance(samples, list)
            or not samples or len(samples) != reference.get("count")):
        raise ValueError("需要完整且已通過 PyTorch 與 ONNX 比對的樣本")
    return receipt, samples, hashlib.sha256(raw).hexdigest()


def read_input(bundle, index, sample, spec):
    if not isinstance(sample, dict) or sample.get("within_tolerance") is not True:
        raise ValueError(f"第 {index + 1} 筆電腦端比對未通過")
    path = bundle / f"{index:06d}.f32"
    payload = path.read_bytes()
    if (len(payload) != 4 * math.prod(spec["input"]["shape"])
            or hashlib.sha256(payload).hexdigest() != sample.get("input_sha256")):
        raise ValueError(f"{path.name} 的大小或 SHA-256 不符")
    return payload


def compare_python(engine, bundle, spec, samples, rows):
    """Replay the same checked inputs after trtexec exits, using one Python context."""
    import torch
    from .trt_runtime import TensorRTClassifier

    if sys.byteorder != "little":
        raise ValueError("參考輸入需要小端序 float32 環境")
    model = TensorRTClassifier(engine)
    codes = spec["codes"]
    for index, (sample, row) in enumerate(zip(samples, rows, strict=True)):
        payload = read_input(bundle, index, sample, spec)
        batch = torch.frombuffer(bytearray(payload), dtype=torch.float32).reshape(spec["input"]["shape"])
        with torch.inference_mode():
            output = model(batch)
        if (not isinstance(output, torch.Tensor) or output.dtype != torch.float32
                or list(output.shape) != spec["output"]["shape"]):
            raise ValueError("TensorRT Python 輸出型別或形狀不符")
        values = scores(output[0].tolist(), len(codes))
        row["python"] = {
            "class_id": codes[values.index(max(values))], "logits": values,
            "vs_onnx": differences(sample["onnx_logits"], values),
            "vs_trtexec": differences(row["engine_logits"], values),
        }
    result = {}
    for key, label in (("vs_onnx", "onnx_class"), ("vs_trtexec", "engine_class")):
        matches = sum(row["python"]["class_id"] == row[label] for row in rows)
        result[key] = summary([row["python"][key] for row in rows], matches)
    return result


def compare_engine(engine, bundle, *, with_python=False):
    engine = engine.resolve()
    receipt, samples, reference_hash = load_reference(engine, bundle)
    spec = receipt["source"]
    codes = spec["codes"]
    environment = inspect_environment()
    binary = environment["trtexec"].get("binary")
    if not binary:
        raise ValueError("找不到可執行的 trtexec")
    binary = str(Path(binary).resolve())

    rows = []
    for index, sample in enumerate(samples):
        payload = read_input(bundle, index, sample, spec)
        expected = scores(sample.get("onnx_logits"), len(codes))
        label = codes[expected.index(max(expected))]
        if label != sample.get("onnx_class") or label != sample.get("torch_class"):
            raise ValueError(f"第 {index + 1} 筆參考分類不一致")
        actual = run_sample(binary, engine, payload, spec)
        rows.append({
            "image_sha256": sample["image_sha256"], "input_sha256": sample["input_sha256"],
            "onnx_class": label, "engine_class": codes[actual.index(max(actual))],
            "engine_logits": actual,
            **differences(expected, actual),
        })
    report = {
        "profile": spec["profile"], "codes": codes, "onnx_sha256": spec["onnx_sha256"],
        "engine_sha256": receipt["engine_sha256"], "reference_sha256": reference_hash,
        "environment_check": environment, "count": len(rows),
        **summary(rows, sum(row["onnx_class"] == row["engine_class"] for row in rows)),
        "samples": rows,
    }
    if with_python:
        report["python"] = compare_python(engine, bundle, spec, samples, rows)
    if verify_engine(engine) != receipt:
        raise ValueError("比對期間引擎檔或清單已變更")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--with-python", action="store_true",
                        help="Also compare the project's TensorRT Python runtime with ONNX and trtexec")
    parser.add_argument("--report", required=True, type=Path, help="New local JSON report")
    args = parser.parse_args()
    try:
        if args.report.exists():
            raise FileExistsError(f"報告已存在，請換檔名 {args.report}")
        data = compare_engine(args.engine, args.bundle, with_python=args.with_python)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps({k: v for k, v in data.items() if k != "samples"}, ensure_ascii=False, indent=2))
    comparisons = [data, *data.get("python", {}).values()]
    return 0 if all(item["top1_matches"] == data["count"] for item in comparisons) else 1


if __name__ == "__main__":
    raise SystemExit(main())
