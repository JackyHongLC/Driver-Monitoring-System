import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from PIL import Image
import torch

from src.distraction.__main__ import export_onnx
from src.distraction.compare import compare, compare_logits
from src.distraction.compare_engine import compare_engine
from src.distraction.deployment import PROFILES, manifest, manifest_path, sha256
from src.distraction.model import build_model, load_model


class CompareTest(unittest.TestCase):
    def test_ties_tolerance_and_invalid_outputs(self):
        codes, _ = PROFILES["state_farm"]
        a = np.zeros((1, 10), dtype=np.float32)
        b = a.copy()
        b[0, 1] = 1e-6
        row = compare_logits(a, b, codes)
        self.assertTrue(row["within_tolerance"])
        self.assertNotEqual(row["torch_class"], row["onnx_class"])
        self.assertFalse(compare_logits(a, a + 1, codes)["within_tolerance"])
        for invalid in (a[:, :9], a.astype(float), np.full_like(a, np.nan)):
            with self.assertRaises(ValueError):
                compare_logits(a, invalid, codes)

    def test_empty_directory_cannot_pass(self):
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "找不到"):
            compare(None, None, Path(tmp))

    def test_same_images_and_wrong_checkpoint(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            images = root / "測試 圖片"
            (images / "nested").mkdir(parents=True)
            Image.new("RGB", (36, 24), "red").save(images / "a.JPG")
            Image.new("L", (25, 39), 90).save(images / "nested" / "b.png")
            checkpoint, exported = root / "best.pt", root / "best.onnx"
            torch.manual_seed(58)
            model = build_model()
            with torch.no_grad():
                model.classifier[-1].bias[1] = 2
            codes, labels = PROFILES["sam_dd"]
            state = dict(profile="sam_dd", codes=codes, labels=labels, state_dict=model.state_dict())
            torch.save(state, checkpoint)
            export_onnx(load_model(checkpoint), torch.zeros(1, 3, 224, 224), exported)

            report = root / "results" / "compare.json"
            command = [sys.executable, "-m", "src.distraction.compare", str(checkpoint),
                       str(exported), str(images), "--report", str(report)]
            subprocess.run(command, check=True, capture_output=True)
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertTrue(data["passed"])
            self.assertEqual((data["count"], data["top1_matches"]), (2, 2))
            self.assertEqual(data["samples"][0]["image_sha256"], sha256(images / "a.JPG"))
            self.assertNotEqual(data["samples"][0]["input_sha256"], data["samples"][1]["input_sha256"])
            self.assertEqual(data["samples"][1]["onnx_class"], "sam1")
            self.assertEqual(data["checkpoint_sha256"], sha256(checkpoint))
            self.assertEqual(data["onnx_sha256"], sha256(exported))
            self.assertNotIn(images.name, json.dumps(data, ensure_ascii=False))

            bundle = root / "board inputs"
            subprocess.run(command[:-2] + ["--bundle", str(bundle)], capture_output=True, check=True)
            transferred = json.loads((bundle / "reference.json").read_text(encoding="utf-8"))
            self.assertEqual(transferred, data)
            for index, row in enumerate(data["samples"]):
                tensor = bundle / f"{index:06d}.f32"
                self.assertEqual(tensor.stat().st_size, 3 * 224 * 224 * 4)
                self.assertEqual(sha256(tensor), row["input_sha256"])
            with self.assertRaises(FileExistsError):
                compare(checkpoint, exported, images, bundle)

            # Feed the real desktop files to the board reader. Only the engine is simulated.
            engine = root / "model.engine"
            engine.write_bytes(b"fixture")
            manifest_path(engine).write_text(json.dumps({
                "engine_sha256": sha256(engine), "source": manifest(exported, "sam_dd"),
            }), encoding="utf-8")
            logits = [row["onnx_logits"] for row in transferred["samples"]]
            with patch("src.distraction.compare_engine.inspect_environment",
                       return_value={"trtexec": {"binary": "trtexec"}}), patch(
                    "src.distraction.compare_engine.run_sample", side_effect=logits):
                result = compare_engine(engine, bundle)
            self.assertEqual(result["top1_matches"], 2)
            self.assertEqual(result["reference_sha256"], sha256(bundle / "reference.json"))

            with torch.no_grad():
                model.classifier[-1].bias[2] = 4
            state["state_dict"] = model.state_dict()
            torch.save(state, checkpoint)
            failed = subprocess.run(command[:-2], capture_output=True)
            self.assertEqual(failed.returncode, 1, failed.stderr)
            self.assertEqual(json.loads(failed.stdout)["top1_matches"], 0)
            self.assertFalse(json.loads(failed.stdout)["passed"])

            (images / "bad.png").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "無法解碼"):
                compare(checkpoint, exported, images)

            # Even a matching file hash cannot correct a mislabeled ONNX graph.
            graph = onnx.load(str(exported))
            onnx.helper.set_model_props(graph, {"distraction.profile": "state_farm"})
            onnx.save(graph, str(exported))
            manifest_path(exported).write_text(json.dumps(manifest(exported, "sam_dd")), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "內嵌"):
                compare(checkpoint, exported, images)
