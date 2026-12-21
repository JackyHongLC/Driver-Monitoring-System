"""Exercise the frame adapter with CPU tensors and a simulated TensorRT context."""
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from src.distraction.deployment import manifest_path, model_spec, sha256
from src.distraction.model import load_inference_model, predict_frame


class TensorRTTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.path = Path(stack.enter_context(TemporaryDirectory())) / "model.engine"
        self.path.write_bytes(b"synthetic engine")
        spec = model_spec("a" * 64, "sam_dd")
        receipt = dict(source=spec, engine_sha256=sha256(self.path))
        manifest_path(self.path).write_text(json.dumps(receipt), encoding="utf-8")
        self.frame = np.zeros((12, 16, 3), dtype=np.uint8)

        trt = Mock()
        stack.enter_context(patch.dict(sys.modules, {"tensorrt": trt}))
        self.deserialize = trt.Runtime.return_value.deserialize_cuda_engine
        engine = self.engine = self.deserialize.return_value
        engine.num_io_tensors = 2
        engine.get_tensor_name.side_effect = ("image", "logits").__getitem__
        modes = {"image": trt.TensorIOMode.INPUT, "logits": trt.TensorIOMode.OUTPUT}
        engine.get_tensor_mode.side_effect = modes.__getitem__
        engine.get_tensor_dtype.return_value = trt.float32
        engine.get_tensor_location.return_value = trt.TensorLocation.DEVICE
        engine.get_tensor_format.return_value = trt.TensorFormat.LINEAR
        engine.get_tensor_shape.side_effect = {"image": (1, 3, 224, 224), "logits": (1, 10)}.__getitem__
        self.context = engine.create_execution_context.return_value

        # Map the adapter's actual addresses back to CPU tensors without dereferencing pointers.
        buffers, bound = {}, {}
        empty = torch.empty

        def allocate(*args, **kwargs):
            if not str(kwargs.get("device")).startswith("cuda"):
                return empty(*args, **kwargs)
            kwargs["device"] = "cpu"
            tensor = empty(*args, **kwargs)
            buffers[tensor.data_ptr()] = tensor
            return tensor

        def bind(name, address):
            bound[name] = buffers[address]
            return True

        def execute(stream_handle):
            self.assertEqual(stream_handle, 42)
            # Black and white frames have opposite signs after normalization.
            winner = 1 if bound["image"].mean().item() < 0 else 9
            bound["logits"].zero_()[0, winner] = 8
            return True

        self.context.set_tensor_address.side_effect = bind
        self.context.execute_async_v3.side_effect = execute
        stack.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
        stack.enter_context(patch.object(torch.cuda, "Stream", return_value=Mock(cuda_stream=42)))
        stack.enter_context(patch.object(torch.cuda, "stream", return_value=nullcontext()))
        stack.enter_context(patch.object(torch, "empty", side_effect=allocate))

    def test_frames_reuse_context_and_missing_image_skips_execution(self):
        model = load_inference_model(self.path)
        first = predict_frame(model, self.frame, 10)
        missing = predict_frame(model, None, 20)
        last = predict_frame(model, self.frame + 255, 30)
        self.assertEqual((first["timestamp_ms"], first["class_id"], first["label"]), (10, "sam1", "喝水"))
        self.assertEqual(missing, dict(timestamp_ms=20, valid=False, class_id=None, label=None,
                                       confidence=None, probabilities=None))
        self.assertEqual((last["timestamp_ms"], last["class_id"], last["label"]), (30, "sam9", "低頭"))
        self.deserialize.assert_called_once_with(b"synthetic engine")
        self.engine.create_execution_context.assert_called_once()
        self.assertEqual(self.context.execute_async_v3.call_count, 2)

    def test_failed_execution_never_returns_previous_logits(self):
        model = load_inference_model(self.path)
        self.assertTrue(predict_frame(model, self.frame, 10)["valid"])
        self.context.execute_async_v3.side_effect = None
        self.context.execute_async_v3.return_value = False
        with self.assertRaises((ValueError, RuntimeError)):
            predict_frame(model, self.frame + 255, 20)

    def test_invalid_engine_io_fails_before_execution(self):
        for name, value in (("num_io_tensors", 3), ("get_tensor_shape", Mock(return_value=(-1, 10))),
                            ("get_tensor_mode", Mock(return_value="invalid")),
                            ("get_tensor_dtype", Mock(return_value="float16")),
                            ("get_tensor_location", Mock(return_value="host")),
                            ("get_tensor_format", Mock(return_value="packed"))):
            with self.subTest(name=name), patch.object(self.engine, name, value):
                with self.assertRaises((ValueError, RuntimeError)):
                    load_inference_model(self.path)
        self.context.execute_async_v3.assert_not_called()

    def test_mismatched_engine_or_source_never_deserializes(self):
        path = manifest_path(self.path)
        original = json.loads(path.read_bytes())
        for change in ({"profile": "state_farm"}, {"onnx_sha256": "wrong"}, {"codes": []},
                       {"input": dict(original["source"]["input"], color="BGR")}):
            receipt = dict(original, source=dict(original["source"], **change))
            path.write_text(json.dumps(receipt), encoding="utf-8")
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_inference_model(self.path)
        path.write_text(json.dumps(original), encoding="utf-8")
        self.path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_inference_model(self.path)
        self.deserialize.assert_not_called()

    def test_invalid_output_and_binding_failure_stop_inference(self):
        model = load_inference_model(self.path)
        self.context.execute_async_v3.side_effect = None
        self.context.execute_async_v3.return_value = True
        model.logits.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "NaN"):
            predict_frame(model, self.frame, 0)
        self.context.set_tensor_address.side_effect = None
        self.context.set_tensor_address.return_value = False
        with self.assertRaises(ValueError):
            load_inference_model(self.path)

    def test_unavailable_runtime_and_reexport_do_not_fall_back_to_checkpoint(self):
        from src.distraction.__main__ import main

        with patch.object(torch.cuda, "is_available", return_value=False), self.assertRaisesRegex(ValueError, "CUDA"):
            load_inference_model(self.path)
        with patch.dict(sys.modules, {"tensorrt": None}), self.assertRaisesRegex(ValueError, "TensorRT"):
            load_inference_model(self.path)
        args = ["classify", str(self.path), "unused.png", "--export-onnx"]
        with patch("sys.argv", args), patch("sys.stderr"), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)
        self.deserialize.assert_not_called()

    def test_dual_view_timer_uses_side_clock_and_restarts_after_missing_frame(self):
        from src.monitor import load_predictors, observe
        from src.warning.replay import preview

        front = self.path.with_suffix(".pt")
        front.touch()
        with patch.dict(sys.modules, {"ultralytics": Mock()}):
            face, side = load_predictors(front, self.path)
            rows = [observe((t, None), (t + 7, None if t == 100 else self.frame), face, side)
                    for t in (0, 100, 200, 300)]
        warnings = list(preview(rows, eye_ms=100, distraction_ms=100, max_gap_ms=100, min_score=.7))
        self.assertEqual([r["distraction"]["state"] for r in warnings], ["pending", "unknown", "pending", "warning"])
        self.assertEqual(warnings[-1]["distraction"]["timestamp_ms"], 307)
        self.assertTrue(all(r["closed_eye"]["state"] == "unknown" for r in warnings))
        self.assertEqual(self.context.execute_async_v3.call_count, 3)
