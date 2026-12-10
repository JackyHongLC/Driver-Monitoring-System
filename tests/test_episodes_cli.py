"""Synthetic SAM-DD predictions through the dual-view episode report."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.distraction.deployment import PROFILES
from src.warning.episodes import main
from test_warning import OPTIONS, sample


class EpisodeCLITest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "雙路.jsonl"
        self.output = Path(tmp.name) / "分心.json"

    def cli(self, rows):
        self.source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        args = ["episodes", str(self.source), "--output", str(self.output), "--eye-ms", "200",
                "--distraction-ms", "300", "--max-gap-ms", "100", "--min-score", ".75"]
        with patch("sys.argv", args), redirect_stderr(io.StringIO()):
            main()

    def test_sam_low_confidence_breaks_warning_and_existing_report_is_preserved(self):
        codes, labels = PROFILES["sam_dd"]
        rows = [sample(t) for t in range(0, 601, 100)]
        for row in rows:
            score = .6 if row["timestamp_ms"] == 400 else .75
            probabilities = dict.fromkeys(codes, 0)
            probabilities.update(sam9=score, sam0=1 - score)
            row["distraction"].update(class_id="sam9", label=labels[9], confidence=score,
                                      probabilities=probabilities)
        self.cli(rows)
        data = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(data["thresholds"], OPTIONS)
        self.assertEqual(data["warning_count"], 1)
        first, second = data["episodes"]
        self.assertEqual(first["actions"], [dict(timestamp_ms=0, class_id="sam9", label="低頭")])
        self.assertEqual((first["warning_ms"], first["end_reason"]), (300, "low_confidence"))
        self.assertEqual((second["start_ms"], second["duration_ms"], second["warning_ms"]), (500, 100, None))
        with self.assertRaises(SystemExit):
            self.cli([sample(0, action=0)])
        self.assertEqual(json.loads(self.output.read_text(encoding="utf-8")), data)

    def test_no_reliable_side_samples_or_bad_late_row_leaves_no_report(self):
        low = sample(0)
        side = low["distraction"]
        side.update(confidence=.6, probabilities=dict(side["probabilities"], c0=.24, c1=.6))
        for rows in ([sample(0, action=2, skew=None)], [low, sample(100, action=2)],
                     [sample(0), sample(100, action=0), {}]):
            with self.assertRaises(SystemExit):
                self.cli(rows)
            self.assertFalse(self.output.exists())
