"""Synthetic SAM-DD classifications, without driver images or model weights."""
from contextlib import nullcontext
import json
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from training.analyze_tester import analyze, summarize


def counts(**observed):
    return {f"sam{i}": 0 for i in range(10)} | observed


class TesterSignalsTest(unittest.TestCase):
    def test_single_pass_keeps_driver_alignment_across_batches(self):
        logits = torch.zeros(66, 10)
        logits[:64, 0] = 8
        logits[64, 9] = 8
        # Last row is a uniform distribution, so its top class fails the threshold.
        validation = TensorDataset(logits, torch.zeros(66, dtype=torch.long))
        validation.samples = [("first", 0, "a")] * 64 + [("second", 0, "b")] * 2
        with patch("training.analyze_tester.verified_tester",
                   return_value=nullcontext((torch.nn.Identity(), None, validation))):
            report = analyze(None, "cpu", .7)
        self.assertEqual(report["samples"], 66)
        self.assertEqual(report["baseline"]["per_class"]["sam0"]["clear"], 65)
        rows = report["filtered"]["normal_by_driver"]
        self.assertCountEqual([(r["clear"], r["positive"], r["unknown"]) for r in rows],
                              [(64, 0, 0), (0, 1, 1)])

    def test_only_scores_below_threshold_are_unknown(self):
        records = [("A", 5, 5, .699), ("A", 5, 5, .7), ("A", 5, 0, .6)]
        classes = summarize(iter(records), .7)["per_class"]
        self.assertEqual(set(classes), set(counts()))
        self.assertEqual(classes["sam5"], dict(samples=3, unknown=2, clear=0, positive=1,
                                               exact=1, accepted_counts=counts(sam5=1)))

    def test_wrong_action_can_still_give_a_positive_signal(self):
        records = [("A", 7, 9, .95), ("A", 7, 0, .81), ("A", 7, 7, .99)]
        row = summarize(records, .7)["per_class"]["sam7"]
        self.assertEqual(row, dict(samples=3, unknown=0, clear=1, positive=2, exact=1,
                                   accepted_counts=counts(sam0=1, sam7=1, sam9=1)))

    def test_normal_misread_as_looking_down_is_counted_without_driver_ids(self):
        records = [("private-one", 0, 9, .9), ("private-two", 0, 0, .8),
                   ("private-one", 0, 9, .5), ("private-two", 7, 9, .9)]
        report = summarize(records, .7)
        self.assertEqual(report["per_class"]["sam0"], dict(
            samples=3, unknown=1, clear=1, positive=1, exact=1, accepted_counts=counts(sam0=1, sam9=1)))
        self.assertCountEqual(report["normal_by_driver"], [
            dict(samples=2, unknown=1, clear=0, positive=1, exact=0, accepted_counts=counts(sam9=1)),
            dict(samples=1, unknown=0, clear=1, positive=0, exact=1, accepted_counts=counts(sam0=1)),
        ])
        self.assertNotIn("private-", json.dumps(report))

    def test_invalid_thresholds_and_nonfinite_scores_are_rejected(self):
        for threshold in (-.01, 1.01, float("nan"), float("inf")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                summarize([("A", 0, 0, .9)], threshold)
        for score in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(score=score), self.assertRaises(ValueError):
                summarize([("A", 0, 0, score)], .7)
