"""Re-evaluate synthetic SAM-DD-style data using a fixed, untrained classifier."""
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from src.distraction.deployment import PROFILES, sha256
from src.distraction.model import build_model
from training.evaluate_distraction import main
from training.state_farm import check_split, open_data
from test_distraction import make_fixture


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        make_fixture(self.root)
        (self.root / "profile.txt").write_text("sam_dd", encoding="utf-8")
        self.path = self.root / "best.pt"
        self.report = self.root / "結果" / "validation.json"
        codes, labels = PROFILES["sam_dd"]
        model = build_model()
        with torch.no_grad():
            model.classifier[-1].weight.zero_()
            model.classifier[-1].bias.zero_()
            model.classifier[-1].bias[1] = 2
        with open_data(self.root, seed=42, train_limit=2, val_limit=1, profile="sam_dd") as (train, val):
            self.state = dict(profile="sam_dd", codes=codes, labels=labels, seed=42, batch_size=4,
                              train_limit=2, val_limit=1, train_size=len(train), validation_size=len(val),
                              split=check_split(train, val, "sam_dd"), state_dict=model.state_dict(),
                              validation_subjects=sorted({s[0] for s in val.samples}),
                              validation={"confusion": [[0, 1] + [0] * 8 for _ in codes]})

    def cli(self):
        torch.save(self.state, self.path)
        args = ["evaluate", str(self.path), "--data", str(self.root), "--report", str(self.report)]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main()

    def test_mismatch_keeps_both_matrices_and_protects_report(self):
        self.state["validation"]["confusion"][0] = [1] + [0] * 9
        self.assertEqual(self.cli(), 1)
        original = self.report.read_bytes()
        report = json.loads(original)
        self.assertTrue(report["split_verified"])
        self.assertFalse(report["confusion_matches"])
        self.assertEqual(report["checkpoint_sha256"], sha256(self.path))
        self.assertEqual(report["original_confusion"][0][0], 1)
        self.assertEqual(report["validation"]["confusion"][0][1], 1)
        self.assertEqual(report["labels"][1], "喝水")
        self.assertEqual(report["validation"]["recall"], [0, 1] + [0] * 8)
        self.assertEqual(report["validation"]["normal_false_alarm"], 1)
        self.assertAlmostEqual(report["validation"]["macro_f1"], 2 / 110)
        self.assertNotIn("validation_subjects", report)
        with self.assertRaises(SystemExit) as error:
            self.cli()
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(self.report.read_bytes(), original)

    def test_legacy_checkpoint_never_claims_verified_split(self):
        del self.state["split"]
        self.assertEqual(self.cli(), 1)
        report = json.loads(self.report.read_bytes())
        self.assertTrue(report["confusion_matches"])
        self.assertFalse(report["split_verified"])

    def test_bad_reference_stops_before_inference(self):
        with patch("training.evaluate_distraction.run_epoch") as run:
            for key, value in (("split", {}), ("validation_subjects", []), ("train_size", 1),
                               ("validation", {"confusion": [[0] * 10 for _ in range(10)]})):
                with self.subTest(key=key), patch.dict(self.state, {key: value}):
                    with self.assertRaises(SystemExit) as error:
                        self.cli()
                    self.assertEqual(error.exception.code, 2)
                    self.assertFalse(self.report.exists())
            run.assert_not_called()
