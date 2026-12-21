"""Exercise training policy on synthetic CPU data without downloading weights."""
from contextlib import nullcontext, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from training import train_distraction as training


class TrainingPolicyTest(unittest.TestCase):
    def test_global_macro_f1_and_fine_tune_patience(self):
        # A better fine-tune epoch resets patience even when the head still wins overall.
        for head_f1, best in ((.8, ("head", 1)), (.65, ("fine_tune", 3))):
            with self.subTest(best=best), TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
                output = Path(tmp) / "run"
                args = ["train", "--output", str(output), "--epochs", "3", "--fine-tune-epochs", "8",
                        "--selection", "macro_f1", "--patience", "2", "--class-weight", "sqrt"]
                counts = [4] + [1] * 9
                targets = torch.tensor([0] * 4 + list(range(1, 10)))
                train = TensorDataset(torch.ones(len(targets), 1), targets)
                val = TensorDataset(torch.ones(10, 1), torch.arange(10))
                val.samples = [("driver", i, str(i)) for i in range(10)]
                split = {"train": {"per_class": dict(zip(training.CODES, counts))},
                         "validation": {"per_class": dict.fromkeys(training.CODES, 1)}}
                model = torch.nn.Module()
                model.classifier = torch.nn.Linear(1, 10)
                scores = iter([head_f1, .6, .55, .4, .35, .7, .7, .69])
                weights = (len(targets) / (10 * torch.tensor(counts))).sqrt()

                def epoch(network, loader, device, optimizer=None, class_weights=None):
                    if optimizer is not None:
                        torch.testing.assert_close(class_weights, weights)
                        return dict(accuracy=.9, loss=.2, macro_f1=.9, normal_false_alarm=0.)
                    self.assertIsNone(class_weights)
                    f1 = next(scores)
                    return dict(accuracy=.95 if f1 == .6 else .8, loss=.4, macro_f1=f1, normal_false_alarm=.1)

                with (patch("sys.argv", args), patch("torch.cuda.is_available", return_value=False),
                      patch.object(training, "open_data", return_value=nullcontext((train, val))),
                      patch.object(training, "check_split", return_value=split),
                      patch.object(training, "build_model", return_value=model),
                      patch.object(training, "extract_features", side_effect=lambda m, data, *args: data),
                      patch.object(training, "run_epoch", side_effect=epoch), redirect_stdout(io.StringIO())):
                    training.main()

                log = (output / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                rows = [json.loads(line) for line in log]
                self.assertEqual([r["phase"] for r in rows], ["head"] * 3 + ["fine_tune"] * 5)
                self.assertEqual([r["epochs_without_improvement"] for r in rows], [0, 0, 0, 0, 1, 0, 1, 2])
                self.assertTrue(rows[-1]["early_stopped"])
                summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["run_status"], "early_stopped")
                checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
                for record in (summary, checkpoint):
                    self.assertEqual((record["phase"], record["epoch"]), best)
                    self.assertEqual(record["validation"]["macro_f1"], max(head_f1, .7))

    def test_weighted_loss_is_training_only(self):
        with torch.random.fork_rng(devices=[]):
            model = torch.nn.Linear(1, 10, bias=False)
        with torch.no_grad():
            model.weight.zero_()
            model.weight[0] = 2
        inputs, targets = torch.ones(4, 1), torch.tensor([0, 0, 0, 1])
        # Unequal total weights per batch expose accidental averaging of batch means.
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
        weights = torch.tensor([.5] + [1.] * 9)
        losses = torch.nn.functional.cross_entropy(model(inputs), targets, reduction="none").detach()
        train = training.run_epoch(model, loader, "cpu", optimizer=Mock(), class_weights=weights)
        val = training.run_epoch(model, loader, "cpu", class_weights=weights)
        expected = (losses * weights[targets]).sum() / weights[targets].sum()
        self.assertAlmostEqual(train["loss"], expected.item(), places=6)
        self.assertAlmostEqual(val["loss"], losses.mean().item(), places=6)
        self.assertEqual(train["confusion"], val["confusion"])
