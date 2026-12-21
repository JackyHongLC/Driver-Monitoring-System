"""Validate a distraction export and run its static CPU graph without PyTorch."""
from pathlib import Path

import numpy as np

from .deployment import verify


def load_session(path, expected_profile=None):
    """Check the local manifest before opening the graph, then verify the runtime interface."""
    path = Path(path)
    try:
        spec = verify(path, expected_profile)
    except OSError as error:
        raise ValueError(f"無法讀取 ONNX 模型或清單：{error}") from error

    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        profile = session.get_modelmeta().custom_metadata_map.get("distraction.profile")
        inputs, outputs = session.get_inputs(), session.get_outputs()
    except Exception as error:
        # ONNX Runtime exposes several separate native exception types.
        raise ValueError(f"ONNX Runtime 無法載入 CPU 模型：{error}") from error
    if profile != spec["profile"]:
        raise ValueError("ONNX 內嵌的類別表與清單不符，請核對或重新匯出")
    for nodes, key, label in ((inputs, "input", "輸入"), (outputs, "output", "輸出")):
        expected = spec[key]
        if len(nodes) != 1:
            raise ValueError(f"ONNX 模型須有且僅有一個{label}")
        node = nodes[0]
        if (node.name != expected["name"] or node.type != "tensor(float)"
                or node.shape != expected["shape"]):
            raise ValueError(f"ONNX {label}名稱、型別或靜態形狀與清單不符")
    return session, spec


def _check_array(values, expected, label):
    if (not isinstance(values, np.ndarray) or values.dtype != np.float32
            or values.shape != tuple(expected["shape"])):
        raise ValueError(f"ONNX {label}須為形狀 {expected['shape']} 的 float32 陣列")
    if not np.isfinite(values).all():
        raise ValueError(f"ONNX {label}含 NaN 或無限值")


def run_logits(session, spec, batch):
    """Run one preprocessed NCHW image and return raw logits, without softmax."""
    _check_array(batch, spec["input"], "輸入")
    try:
        logits, = session.run([spec["output"]["name"]], {spec["input"]["name"]: batch})
    except Exception as error:
        raise ValueError(f"ONNX Runtime 推論失敗：{error}") from error
    _check_array(logits, spec["output"], "輸出")
    return logits
