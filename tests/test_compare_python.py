"""Compare synthetic desktop tensors through two simulated TensorRT entry points."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
from unittest.mock import patch

import torch

from src.distraction import compare_engine
from src.distraction.deployment import sha256
from test_compare_engine import EngineFixture


class PythonComparisonTest(EngineFixture):
    def setUp(self):
        super().setUp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.run_sample = stack.enter_context(patch.object(compare_engine, "run_sample", return_value=self.values))
        self.load = stack.enter_context(patch("src.distraction.trt_runtime.TensorRTClassifier"))
        self.model = self.load.return_value
        self.report = self.root / "comparison.json"

    def cli(self):
        args = ["compare_engine", str(self.engine), str(self.root),
                "--with-python", "--report", str(self.report)]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return compare_engine.main()

    def test_reuses_classifier_and_passes_both_exact_inputs(self):
        second = self.root / "000001.f32"
        second.write_bytes(torch.linspace(-1, 1, 3 * 224 * 224).numpy().tobytes())
        self.reference["samples"].append(dict(self.reference["samples"][0], input_sha256=sha256(second),
                                              image_sha256="c" * 64))
        self.reference["count"] = 2
        self.save_reference()
        self.model.return_value = torch.tensor([self.values], dtype=torch.float32)
        report = compare_engine.compare_engine(self.engine, self.root, with_python=True)
        self.load.assert_called_once_with(self.engine)
        self.assertEqual((self.model.call_count, self.run_sample.call_count), (2, 2))
        for i, path in enumerate((self.tensor, second)):
            batch = self.model.call_args_list[i].args[0]
            self.assertEqual((batch.device.type, batch.dtype), ("cpu", torch.float32))
            self.assertEqual(tuple(batch.shape), (1, 3, 224, 224))
            self.assertEqual(batch.numpy().tobytes(), path.read_bytes())
            self.assertEqual(self.run_sample.call_args_list[i].args[2], path.read_bytes())
        self.assertEqual(report["top1_matches"], 2)
        for key in ("vs_onnx", "vs_trtexec"):
            stats = report["python"][key]
            self.assertEqual((stats["top1_matches"], stats["max_logit_diff"], stats["max_probability_diff"]), (2, 0, 0))

    def test_python_disagreement_keeps_pairwise_differences_and_fails_cli(self):
        self.run_sample.return_value = [2, 3] + [0] * 8
        values = [4, 3] + [0] * 8
        self.model.return_value = torch.tensor([values], dtype=torch.float32)
        self.assertEqual(self.cli(), 1)
        report = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertEqual(report["top1_matches"], 1)
        row = report["samples"][0]["python"]
        self.assertEqual((row["class_id"], row["logits"]), ("sam0", values))
        for key, delta in (("vs_onnx", 4), ("vs_trtexec", 2)):
            self.assertEqual(report["python"][key]["top1_matches"], 0)
            self.assertEqual(row[key]["max_logit_diff"], delta)
            self.assertGreater(row[key]["max_probability_diff"], 0)
            for metric in ("max_logit_diff", "max_probability_diff"):
                self.assertEqual(report["python"][key][metric], row[key][metric])

    def test_invalid_logits_or_execution_failure_leave_no_report(self):
        for result in (torch.full((1, 10), float("nan")), torch.zeros(1, 9), torch.zeros(1, 10).half(),
                       RuntimeError("execution failed")):
            with self.subTest(result=result):
                self.model.side_effect = [result]
                with self.assertRaises(SystemExit) as error:
                    self.cli()
                self.assertEqual(error.exception.code, 2)
                self.assertFalse(self.report.exists())

    def test_input_changed_after_trtexec_cannot_reach_python(self):
        def change_input(*args):
            self.tensor.write_bytes(b"x" * self.tensor.stat().st_size)
            return self.values

        self.run_sample.side_effect = change_input
        with self.assertRaisesRegex(ValueError, "000000.f32"):
            compare_engine.compare_engine(self.engine, self.root, with_python=True)
        self.model.assert_not_called()

    def test_trtexec_only_disagreement_is_not_hidden_by_python_match(self):
        self.run_sample.return_value = [4, 3] + [0] * 8
        self.model.return_value = torch.tensor([self.values], dtype=torch.float32)
        self.assertEqual(self.cli(), 1)
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report["top1_matches"], 0)
        self.assertEqual(report["python"]["vs_onnx"]["top1_matches"], 1)
        self.assertEqual(report["python"]["vs_trtexec"]["top1_matches"], 0)

    def test_optional_runtime_failure_cannot_be_reported_as_trtexec_only_success(self):
        self.load.side_effect = ImportError("unavailable")
        with self.assertRaises(SystemExit) as error:
            self.cli()
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.report.exists())
