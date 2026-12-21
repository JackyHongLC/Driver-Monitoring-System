import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from src.distraction.deployment import PROFILES, manifest, manifest_path, verify


class TransferTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / "分類 model.onnx"
        self.model.write_bytes(b"fixture")

    def save(self, data):
        manifest_path(self.model).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def test_both_profiles_and_wrong_target(self):
        for profile, code in (("state_farm", "c1"), ("sam_dd", "sam1")):
            self.save(manifest(self.model, profile))
            data = verify(self.model, profile)
            self.assertEqual(data["codes"][1], code)
            self.assertEqual(data["input"]["shape"], [1, 3, 224, 224])
        with self.assertRaises(ValueError):
            verify(self.model, "state_farm")

    def test_missing_manifest_and_changed_bytes(self):
        with self.assertRaises(FileNotFoundError):
            verify(self.model)
        self.save(manifest(self.model, "sam_dd"))
        self.model.write_bytes(b"another model")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify(self.model)

    def test_cli_without_installed_packages(self):
        self.save(manifest(self.model, "sam_dd"))
        command = [sys.executable, "-S", "-X", "utf8", "-m", "src.distraction.deployment",
                   str(self.model), "--profile"]
        result = subprocess.run(command + ["sam_dd"], capture_output=True, check=True)
        self.assertEqual(json.loads(result.stdout)["labels"][1], "喝水")
        wrong = subprocess.run(command + ["state_farm"], capture_output=True)
        self.assertNotEqual(wrong.returncode, 0)

    def test_reject_changed_order_and_preprocessing(self):
        data = manifest(self.model, "state_farm")
        data["labels"].reverse()
        self.save(data)
        with self.assertRaises(ValueError):
            verify(self.model)
        data = manifest(self.model, "sam_dd")
        data["input"]["color"] = "BGR"
        self.save(data)
        with self.assertRaises(ValueError):
            verify(self.model)

    def test_export_from_checkpoint_and_failed_replacement(self):
        import onnx
        import torch
        from src.distraction.__main__ import export_onnx
        from src.distraction.model import build_model, load_model

        codes, labels = PROFILES["sam_dd"]
        checkpoint = self.model.with_suffix(".pt")
        torch.save(dict(profile="sam_dd", codes=codes, labels=labels,
                        state_dict=build_model().state_dict()), checkpoint)
        model = load_model(checkpoint)
        sample = torch.linspace(-2, 2, 3 * 224 * 224).reshape(1, 3, 224, 224)
        export_onnx(model, sample, self.model)
        data = verify(self.model, "sam_dd")
        graph = onnx.load(str(self.model))
        props = {p.key: p.value for p in graph.metadata_props}
        self.assertEqual(props["distraction.profile"], data["profile"])
        for tensor, spec in ((graph.graph.input[0], data["input"]),
                             (graph.graph.output[0], data["output"])):
            self.assertEqual(tensor.name, spec["name"])
            self.assertEqual([d.dim_value for d in tensor.type.tensor_type.shape.dim], spec["shape"])
        with self.assertRaises(ValueError):
            export_onnx(model, torch.full_like(sample, float("nan")), self.model)
        self.assertEqual(verify(self.model), data)
