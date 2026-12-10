"""Single-stream TensorRT inference for a trusted, locally built distraction engine."""
import torch

from .deployment import PROFILES, verify_engine


def _check_io(engine, spec, trt):
    names = {spec["input"]["name"], spec["output"]["name"]}
    if engine.num_io_tensors != 2 or {engine.get_tensor_name(i) for i in range(2)} != names:
        raise ValueError("TensorRT 引擎輸入輸出名稱或數量不符")
    for key, mode in (("input", trt.TensorIOMode.INPUT), ("output", trt.TensorIOMode.OUTPUT)):
        name = spec[key]["name"]
        if (engine.get_tensor_mode(name) != mode
                or tuple(engine.get_tensor_shape(name)) != tuple(spec[key]["shape"])
                or engine.get_tensor_dtype(name) != trt.float32
                or engine.get_tensor_location(name) != trt.TensorLocation.DEVICE
                or engine.get_tensor_format(name) != trt.TensorFormat.LINEAR):
            raise ValueError(f"TensorRT 的 {name} 須符合清單的固定形狀、方向及 GPU 端線性 float32 格式")


class TensorRTClassifier:
    """Reuse one context and two device buffers for sequential, single-frame calls."""

    def __init__(self, path):
        raw = path.read_bytes()
        spec = verify_engine(path, raw)["source"]
        self.profile = spec["profile"]
        self.codes, self.labels = PROFILES[self.profile]
        if not torch.cuda.is_available():
            raise ValueError("使用 .engine 需要支援 CUDA 的 PyTorch 與可用的 GPU")
        try:
            import tensorrt as trt
        except ImportError as error:
            raise ValueError("請確認目前的 Python 環境可匯入板端 TensorRT") from error

        self.stream = torch.cuda.Stream()
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(raw)
        if self.engine is None:
            raise ValueError("無法載入 TensorRT 引擎，請核對板型及版本並在目標板重建")
        try:
            _check_io(self.engine, spec, trt)
            self.context = self.engine.create_execution_context()
            if self.context is None or not hasattr(self.context, "execute_async_v3"):
                raise ValueError("無法建立支援 execute_async_v3 的 TensorRT 執行環境")
            with torch.cuda.stream(self.stream):
                self.image = torch.empty(spec["input"]["shape"], device="cuda", dtype=torch.float32)
                self.logits = torch.empty(spec["output"]["shape"], device="cuda", dtype=torch.float32)
            for key, tensor in (("input", self.image), ("output", self.logits)):
                if not self.context.set_tensor_address(spec[key]["name"], tensor.data_ptr()):
                    raise ValueError("無法綁定 TensorRT 輸入或輸出緩衝區")
        except AttributeError as error:
            raise ValueError("請確認 TensorRT 支援具名張量與 execute_async_v3") from error

    def __call__(self, batch):
        if (batch.device.type != "cpu" or batch.dtype != torch.float32
                or batch.shape != self.image.shape or not torch.isfinite(batch).all()):
            raise ValueError("TensorRT 前處理結果須為符合清單的有限 CPU float32 張量")
        with torch.cuda.stream(self.stream):
            self.image.copy_(batch)
            if not self.context.execute_async_v3(stream_handle=self.stream.cuda_stream):
                raise RuntimeError("TensorRT 推論失敗")
            # The blocking copy on this same stream finishes before the buffers are reused.
            result = self.logits.cpu()
        if not torch.isfinite(result).all():
            raise ValueError("TensorRT 輸出含 NaN 或無限值")
        return result
