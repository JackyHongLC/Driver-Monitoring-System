"""Offline monitor JSONL to warning HTML, without models or third-party packages."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from src.distraction.deployment import PROFILES
from src.ui.warnings import render_monitor
from src.warning.replay import preview
from test_warning import sample
from test_warning_ui import embedded


OPTIONS = dict(eye_ms=100, distraction_ms=200, max_gap_ms=100, min_score=.7)
FLAGS = ["--eye-ms", "100", "--distraction-ms", "200", "--max-gap-ms", "100", "--min-score", "0.7"]


def sam_sample(time):
    row = sample(time)
    side = row["distraction"]
    codes, names = PROFILES["sam_dd"]
    side.update(class_id=codes[1], label=names[1], probabilities=dict(zip(codes, side["probabilities"].values())))
    return row


class MonitorUITest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "觀測.jsonl"
        self.output = Path(tmp.name) / "展示.html"

    def write(self, rows):
        self.source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    def cli(self, *args):
        return subprocess.run([sys.executable, "-S", "-m", "src.ui.warnings", "--monitor", str(self.source),
                               *args, "--output", str(self.output)], capture_output=True)

    def test_cli_keeps_timers_and_only_public_action_fields(self):
        rows = [sample(t, skew=5) for t in (0, 100, 200)]
        for record in (rows[0], rows[0]["fatigue"], rows[0]["distraction"]):
            record["private"] = "private-camera-id"
        self.write(rows)
        self.cli(*FLAGS).check_returncode()
        data = embedded(self.output)
        self.assertIs(data["example"], False)
        self.assertEqual(data["thresholds"], OPTIONS)
        self.assertEqual(data["rows"], list(preview(rows, **OPTIONS)))
        self.assertEqual(data["starts"], [1, 2])
        self.assertEqual(data["actions"], [dict(class_id="c1", label="右手傳訊息", confidence=.82)] * 3)
        self.assertNotIn("private-camera-id", self.output.read_text(encoding="utf-8"))

    def test_low_score_is_visible_but_missing_side_never_reuses_an_action(self):
        low = sample(100)
        side = low["distraction"]
        side.update(confidence=.6, probabilities=dict(side["probabilities"], c0=.24, c1=.6))
        rows = [sample(0), low, sample(200, action=2),
                dict(sample(300, action=2, skew=None), unpaired_view="front"),
                dict(sample(400, eyes=None, action=0, skew=None), unpaired_view="side")]
        self.write(rows)
        render_monitor(self.source, self.output, **OPTIONS)
        data = embedded(self.output)
        self.assertEqual(data["rows"], list(preview(rows, **OPTIONS)))
        self.assertEqual(data["rows"][1]["distraction"]["state"], "unknown")
        self.assertEqual(data["actions"], [
            dict(class_id="c1", label="右手傳訊息", confidence=.82),
            dict(class_id="c1", label="右手傳訊息", confidence=.6),
            None, None, dict(class_id="c0", label="正常駕駛", confidence=.91),
        ])

    def test_sam_dd_uses_its_own_label_for_class_one(self):
        self.write([sam_sample(0)])
        render_monitor(self.source, self.output, **OPTIONS)
        self.assertEqual(embedded(self.output)["actions"], [dict(class_id="sam1", label="喝水", confidence=.82)])

    def test_invalid_later_record_leaves_no_partial_html(self):
        bad_label = sample(100)
        bad_label["distraction"]["label"] = "</script>"
        for second in (sam_sample(100), bad_label, sample(0), {}):
            with self.subTest(second=second):
                self.write([sample(0), second])
                with self.assertRaises(ValueError):
                    render_monitor(self.source, self.output, **OPTIONS)
                self.assertFalse(self.output.exists())

    def test_cli_requires_all_thresholds_and_one_source(self):
        self.write([sample(0)])
        incomplete = [FLAGS[:i] + FLAGS[i + 2:] for i in range(0, len(FLAGS), 2)]
        for args in incomplete + [[str(self.source), *FLAGS]]:
            with self.subTest(args=args):
                self.assertEqual(self.cli(*args).returncode, 2)
                self.assertFalse(self.output.exists())

    def test_thresholds_require_monitor_and_zero_is_a_valid_score(self):
        rejected = subprocess.run([sys.executable, "-S", "-m", "src.ui.warnings", *FLAGS,
                                   "--output", str(self.output)], capture_output=True)
        self.assertEqual(rejected.returncode, 2)
        self.assertFalse(self.output.exists())
        self.write([sample(0)])
        self.cli(*FLAGS[:-1], "0").check_returncode()
        self.assertEqual(embedded(self.output)["thresholds"]["min_score"], 0)
