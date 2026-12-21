"""Synthetic SAM-DD predictions through the dual-view episode report."""
from contextlib import redirect_stderr
import hashlib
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
        self.run_cli()

    def run_cli(self, *extra):
        args = ["episodes", str(self.source), "--output", str(self.output), "--eye-ms", "200",
                "--distraction-ms", "300", "--max-gap-ms", "100", "--min-score", ".75", *extra]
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
        self.assertNotIn("review", data)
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

    def test_review_uses_side_clock_and_hashes_the_original_bytes(self):
        rows = [sample(t, skew=7) for t in range(0, 901, 100) if t != 400]
        raw = "\r\n".join(json.dumps(row, ensure_ascii=False) for row in rows).encode("utf-8-sig")
        self.source.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        labels = self.source.with_suffix(".json")
        intervals = [dict(start_ms=7, end_ms=308, state="normal"),
                     dict(start_ms=507, end_ms=807, state="distracted")]
        labels.write_text(json.dumps(dict(monitor_sha256=digest.upper(), intervals=intervals)), encoding="utf-8-sig")
        self.run_cli("--annotations", str(labels))
        report = json.loads(self.output.read_bytes())
        self.assertEqual(report["warning_count"], 2)
        self.assertEqual([e["verdict"] for e in report["episodes"]], ["false_alarm", "unverified"])
        self.assertEqual(report["review"], dict(monitor_sha256=digest,
                         annotations_sha256=hashlib.sha256(labels.read_bytes()).hexdigest(),
                         counts=dict(false_alarm=1, supported=0, unverified=1)))

    def test_wrong_recording_or_invalid_annotations_leave_no_report(self):
        self.source.write_text(json.dumps(sample(0)), encoding="utf-8")
        labels = self.source.with_suffix(".json")
        digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
        for data in ([], {}, dict(monitor_sha256="0" * 64, intervals=[]), dict(monitor_sha256=digest)):
            labels.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(SystemExit):
                self.run_cli("--annotations", str(labels))
            self.assertFalse(self.output.exists())
