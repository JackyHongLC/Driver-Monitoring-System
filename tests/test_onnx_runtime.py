"""Exercise ONNX Runtime on a tiny local graph without a checkpoint or camera."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from src.distraction.__main__ import main as classify
from src.distraction.deployment import OPSET, manifest, manifest_path
from src.distraction.onnx_runtime import load_session, run_logits


class OnnxRuntimeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "分類.onnx"
        self.batch = np.zeros((1, 3, 224, 224), dtype=np.float32)
        self.logits = np.arange(10, dtype=np.float32).reshape(1, 10)

    def save(self, *, profile="sam_dd", image="image", shape=(1, 3, 224, 224),
             dtype=TensorProto.FLOAT, output="logits", values=None):
        tensor = numpy_helper.from_array(self.logits if values is None else values)
        node = helper.make_node("Constant", [], [output], value=tensor)
        source = helper.make_tensor_value_info(image, dtype, shape)
        target = helper.make_tensor_value_info(output, tensor.data_type, tensor.dims)
        graph = helper.make_graph([node], "fixture", [source], [target])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=8)
        if profile is not None:
            helper.set_model_props(model, {"distraction.profile": profile})
        onnx.checker.check_model(model)
        onnx.save(model, str(self.path))
        spec = manifest(self.path, "sam_dd")
        manifest_path(self.path).write_text(json.dumps(spec), encoding="utf-8")
        return spec

    def test_real_session_returns_raw_float32_logits(self):
        expected = self.save()
        session, spec = load_session(self.path, expected_profile="sam_dd")
        self.assertEqual(spec, expected)
        result = run_logits(session, spec, self.batch)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, self.logits)

    def test_single_image_uses_state_farm_names_and_refuses_reexport(self):
        self.logits[0, 1] = 20
        self.save(profile="state_farm")
        manifest_path(self.path).write_text(json.dumps(manifest(self.path, "state_farm")), encoding="utf-8")
        image = self.path.with_suffix(".png")
        Image.new("RGB", (25, 41), "red").save(image)
        args = ["classify", str(self.path), str(image)]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()) as out:
            classify()
        row = json.loads(out.getvalue())
        self.assertEqual((row["class_id"], row["label"]), ("c1", "右手傳訊息"))
        before = self.path.read_bytes()
        with patch("sys.argv", args + ["--export-onnx"]), patch("sys.stderr"), self.assertRaises(SystemExit) as e:
            classify()
        self.assertEqual(e.exception.code, 2)
        self.assertEqual(self.path.read_bytes(), before)

    def test_dual_predictor_reuses_session_and_skips_missing_side(self):
        from src.monitor import load_predictors, observe
        from src.warning.replay import preview

        self.logits[0, 1] = 20
        self.save()
        front = self.path.with_suffix(".pt")
        front.touch()
        frame = np.zeros((15, 21, 3), dtype=np.uint8)
        with patch.dict("sys.modules", {"ultralytics": Mock()}), \
                patch.object(ort, "InferenceSession", wraps=ort.InferenceSession) as session:
            eyes, side = load_predictors(front, self.path)
            rows = [observe(None, (t, image), eyes, side)
                    for t, image in ((0, frame), (100, None), (200, frame), (300, frame))]
            session.assert_called_once()
        self.assertEqual(rows[0]["distraction"]["class_id"], "sam1")
        self.assertEqual(rows[0]["distraction"]["label"], "喝水")
        self.assertIsNone(rows[1]["distraction"]["probabilities"])
        warnings = list(preview(rows, eye_ms=100, distraction_ms=100, max_gap_ms=100, min_score=.7))
        self.assertEqual([w["distraction"]["state"] for w in warnings],
                         ["pending", "unknown", "pending", "warning"])
        self.assertTrue(all(w["closed_eye"] is None for w in warnings))

    def test_invalid_export_stops_before_opening_cameras(self):
        from src import live

        self.save(output="wrong_output")
        front = self.path.with_suffix(".pt")
        front.touch()
        output = self.path.with_suffix(".jsonl")
        args = ["live", "--front", "0", "--side", "1", "--samples", "1", "--tolerance-ms", "20",
                "--fatigue", str(front), "--distraction", str(self.path), "--output", str(output),
                "--eye-ms", "100", "--distraction-ms", "200", "--max-gap-ms", "100", "--min-score", ".7"]
        yolo = Mock()
        with patch.dict("sys.modules", {"ultralytics": yolo}), patch("sys.argv", args), \
                patch("sys.stderr"), patch.object(live, "open_pair") as cameras:
            with self.assertRaises(SystemExit) as error:
                live.main()
        self.assertEqual(error.exception.code, 2)
        yolo.YOLO.assert_not_called()
        cameras.assert_not_called()
        self.assertFalse(output.exists())

    def test_load_checks_hash_requested_profile_and_embedded_profile(self):
        self.save()
        with self.assertRaises(ValueError):
            load_session(self.path, expected_profile="state_farm")
        model = onnx.load(str(self.path))
        model.doc_string = "changed after transfer"
        onnx.save(model, str(self.path))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_session(self.path)
        for profile in (None, "state_farm"):
            self.save(profile=profile)
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                load_session(self.path)

    def test_actual_graph_signature_must_match_even_with_a_fresh_hash(self):
        for change in (dict(image="pixels"), dict(shape=(1, 224, 224, 3)), dict(dtype=TensorProto.DOUBLE),
                       dict(output="scores"), dict(values=self.logits[0]), dict(values=self.logits.astype(float))):
            with self.subTest(change=change):
                self.save(**change)
                with self.assertRaises(ValueError):
                    load_session(self.path)

    def test_reject_invalid_batches_and_runtime_results(self):
        spec = self.save()
        session = Mock()
        session.run.return_value = [self.logits]
        for batch in (self.batch[0], self.batch.astype(float), np.full_like(self.batch, np.nan)):
            with self.assertRaises(ValueError):
                run_logits(session, spec, batch)
        session.run.assert_not_called()
        for result in (self.logits[0], self.logits.astype(float), np.full_like(self.logits, np.inf),
                       np.full_like(self.logits, np.nan)):
            session.run.return_value = [result]
            with self.assertRaises(ValueError):
                run_logits(session, spec, self.batch)
