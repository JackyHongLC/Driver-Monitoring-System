import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.distraction import compare_engine
from src.distraction.deployment import manifest_path, model_spec, sha256


class EngineFixture(unittest.TestCase):
    """A synthetic board input, engine receipt and reference shared by both paths."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.engine = self.root / "測試 model.engine"
        self.engine.write_bytes(b"fixture")
        spec = model_spec("a" * 64, "sam_dd")
        manifest_path(self.engine).write_text(json.dumps({
            "engine_sha256": sha256(self.engine), "source": spec,
        }), encoding="utf-8")
        self.tensor = self.root / "000000.f32"
        self.tensor.write_bytes(bytes(3 * 224 * 224 * 4))
        self.values = [0, 3] + [0] * 8
        self.reference = {
            "profile": "sam_dd", "onnx_sha256": spec["onnx_sha256"], "codes": spec["codes"],
            "count": 1, "passed": True, "samples": [{
                "image_sha256": "b" * 64, "input_sha256": sha256(self.tensor),
                "onnx_class": "sam1", "torch_class": "sam1", "within_tolerance": True,
                "onnx_logits": self.values,
            }],
        }
        self.save_reference()
        self.output = {"name": "logits", "dimensions": "(1, 10)", "values": self.values}
        environment = patch.object(compare_engine, "inspect_environment",
                                   return_value={"trtexec": {"binary": "trtexec"}})
        environment.start()
        self.addCleanup(environment.stop)

    def save_reference(self):
        (self.root / "reference.json").write_text(json.dumps(self.reference), encoding="utf-8")


class EngineComparisonTest(EngineFixture):
    def simulate(self, command, cwd, **kwargs):
        self.assertIn(f"--loadEngine={self.engine.resolve()}", command)
        self.assertIn("--loadInputs=image:input.f32", command)
        self.assertIn("--exportOutput=output.json", command)
        self.assertEqual((Path(cwd) / "input.f32").read_bytes(), self.tensor.read_bytes())
        (Path(cwd) / "output.json").write_text(json.dumps([self.output]), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    def cli(self, name):
        report = self.root / name
        args = ["compare_engine", str(self.engine), str(self.root), "--report", str(report)]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()):
            status = compare_engine.main()
        return status, json.loads(report.read_text(encoding="utf-8"))

    def test_match_and_disagreement_both_keep_scores(self):
        with patch.object(subprocess, "run", side_effect=self.simulate):
            status, result = self.cli("match.json")
            self.assertEqual(status, 0)
            self.assertNotIn("python", result)
            self.assertNotIn("python", result["samples"][0])
            self.assertEqual(result["top1_matches"], 1)
            self.assertEqual(result["max_probability_diff"], 0)
            self.output.update(dimensions="1x10", values=[4, 3] + [0] * 8)
            status, result = self.cli("different.json")
            self.assertEqual(status, 1)
            self.assertEqual(result["samples"][0]["engine_class"], "sam0")
            self.assertEqual(result["max_logit_diff"], 4)
            self.assertGreater(result["max_probability_diff"], 0)

    def test_mixed_artifacts_never_run(self):
        with patch.object(subprocess, "run") as run:
            for key, value in (("passed", False), ("count", 0), ("codes", []), ("onnx_sha256", "c" * 64)):
                original = self.reference[key]
                self.reference[key] = value
                self.save_reference()
                with self.assertRaises(ValueError):
                    compare_engine.compare_engine(self.engine, self.root)
                self.reference[key] = original
            self.save_reference()
            self.tensor.write_bytes(b"x" * self.tensor.stat().st_size)
            with self.assertRaisesRegex(ValueError, "000000.f32"):
                compare_engine.compare_engine(self.engine, self.root)
            self.engine.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "引擎檔案"):
                compare_engine.compare_engine(self.engine, self.root)
            run.assert_not_called()

    def test_bad_tool_output_cannot_pass(self):
        with patch.object(subprocess, "run", side_effect=self.simulate):
            for key, value in (("name", "other"), ("dimensions", "10x1"), ("values", [1]),
                               ("values", [float("nan")] * 10)):
                original = self.output[key]
                self.output[key] = value
                with self.assertRaises(ValueError):
                    compare_engine.compare_engine(self.engine, self.root)
                self.output[key] = original
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "failed")):
            with self.assertRaisesRegex(ValueError, "failed"):
                compare_engine.compare_engine(self.engine, self.root)

    def test_changed_build_receipt_invalidates_comparison(self):
        def replace_receipt(*args):
            path = manifest_path(self.engine)
            receipt = json.loads(path.read_bytes())
            receipt["source"]["onnx_sha256"] = "c" * 64
            path.write_text(json.dumps(receipt), encoding="utf-8")
            return self.values

        with patch.object(compare_engine, "run_sample", side_effect=replace_receipt):
            with self.assertRaisesRegex(ValueError, "清單已變更"):
                compare_engine.compare_engine(self.engine, self.root)
