"""Offline monitor JSONL to warning HTML, without models or third-party packages."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from src.distraction.deployment import PROFILES
from src.ui.warnings import render_monitor
from src.warning.replay import preview
from src.warning.yawns import analyze
from test_warning import sample
from test_warning_ui import embedded


OPTIONS = dict(eye_ms=100, distraction_ms=200, max_gap_ms=100, min_score=.7)
FLAGS = ["--eye-ms", "100", "--distraction-ms", "200", "--max-gap-ms", "100", "--min-score", "0.7"]
YAWN_OPTIONS = dict(min_yawn_ms=100, separation_ms=100, window_ms=1000, min_count=2)
YAWN_FLAGS = ["--min-yawn-ms", "100", "--separation-ms", "100", "--window-ms", "1000", "--min-count", "2"]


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

    def annotations(self, intervals):
        path = self.source.with_name("private-labels.json")
        data = dict(monitor_sha256=hashlib.sha256(self.source.read_bytes()).hexdigest(), intervals=intervals)
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)

    def cli(self, *args, monitor=True):
        source = ["--monitor", str(self.source)] if monitor else []
        return subprocess.run([sys.executable, "-S", "-m", "src.ui.warnings", *source,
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
        self.assertNotIn("review", data)
        self.assertNotIn("yawns", data)
        self.assertNotIn("yawn_thresholds", data)
        self.assertEqual(data["rows"], list(preview(rows, **OPTIONS)))
        self.assertEqual(data["starts"], [1, 2])
        self.assertEqual(data["actions"], [dict(class_id="c1", label="右手傳訊息", confidence=.82)] * 3)
        self.assertNotIn("private-camera-id", self.output.read_text(encoding="utf-8"))

    def test_review_indexes_side_onsets_without_exposing_annotations(self):
        rows = [sample(t, action=0 if t == 300 else 1, skew=5) for t in range(0, 601, 100)]
        rows.insert(1, sample(50, action=2, skew=None))  # Front only.
        self.write(rows)
        labels = self.annotations([dict(start_ms=5, end_ms=206, state="normal", note="private-note"),
                                   dict(start_ms=405, end_ms=606, state="distracted")])
        self.cli(*FLAGS, *YAWN_FLAGS, "--annotations", labels).check_returncode()
        data = embedded(self.output)
        self.assertEqual(data["review"], dict(counts=dict(false_alarm=1, supported=1, unverified=0), events=[
            dict(start_index=0, index=3, start_ms=5, warning_ms=205, verdict="false_alarm"),
            dict(start_index=5, index=7, start_ms=405, warning_ms=605, verdict="supported"),
        ]))
        self.assertEqual(data["starts"], [2, 3, 7])
        self.assertEqual(data["rows"], list(preview(rows, **OPTIONS)))
        self.assertEqual(len(data["yawns"]), len(rows))
        self.assertIsNone(data["actions"][1])
        html = self.output.read_text(encoding="utf-8")
        for private in (Path(labels).name, "private-note", "monitor_sha256"):
            self.assertNotIn(private, html)

    def test_review_requires_matching_monitor_and_a_readable_side(self):
        self.write([sample(0)])
        labels = self.annotations([])
        self.assertEqual(self.cli("--annotations", labels, monitor=False).returncode, 2)
        self.assertFalse(self.output.exists())
        self.write([sample(100)])
        self.assertEqual(self.cli(*FLAGS, "--annotations", labels).returncode, 2)
        self.assertFalse(self.output.exists())
        self.write([sample(0, action=2), sample(100, action=2, skew=None)])
        self.assertEqual(self.cli(*FLAGS, "--annotations", self.annotations([])).returncode, 2)
        self.assertFalse(self.output.exists())

    def test_review_gap_restarts_candidate_and_unlabeled_onset_remains_unverified(self):
        rows = [sample(t) for t in (0, 100, 201, 301, 401, 501)]
        self.write(rows)
        self.cli(*FLAGS, "--annotations", self.annotations([])).check_returncode()
        data = embedded(self.output)
        self.assertEqual(data["review"]["events"], [
            dict(start_index=2, index=4, start_ms=201, warning_ms=401, verdict="unverified"),
        ])
        self.assertEqual(data["review"]["counts"]["unverified"], 1)

    def test_review_excludes_eye_only_alerts_and_untriggered_side_candidates(self):
        self.write([sample(0), sample(100)])
        self.cli(*FLAGS, "--annotations", self.annotations([])).check_returncode()
        data = embedded(self.output)
        self.assertEqual(data["starts"], [1])
        self.assertEqual(data["review"], dict(counts=dict(false_alarm=0, supported=0, unverified=0), events=[]))

    def test_yawns_use_front_clock_and_skip_side_only_rows_without_changing_alerts(self):
        rows = [dict(sample(t + 5, ("closed_eye", "yawning"), skew=-5), timestamp_ms=t)
                for t in (0, 100, 200)]
        rows.insert(1, sample(50, eyes=None, skew=None))
        rows.append(sample(300, eyes=None))
        self.write(rows)
        self.cli(*FLAGS, *YAWN_FLAGS).check_returncode()
        data = embedded(self.output)
        expected = list(analyze(rows, **YAWN_OPTIONS, max_gap_ms=100, min_score=.7))
        expected.insert(1, None)
        self.assertEqual(data["yawn_thresholds"], YAWN_OPTIONS)
        self.assertEqual(data["yawns"], expected)
        self.assertEqual(data["rows"], list(preview(rows, **OPTIONS)))
        self.assertEqual(data["starts"], [2, 3])

    def test_side_only_recording_has_no_yawn_observations(self):
        self.write([sample(t, eyes=None, skew=None) for t in (0, 100)])
        self.cli(*FLAGS, *YAWN_FLAGS).check_returncode()
        self.assertEqual(embedded(self.output)["yawns"], [None, None])

    def test_example_has_two_yawn_candidates_and_original_warning_starts(self):
        self.cli(monitor=False).check_returncode()
        data = embedded(self.output)
        self.assertEqual(len(data["yawns"]), len(data["rows"]))
        yawns = data["yawns"]
        self.assertEqual([y["timestamp_ms"] for y in yawns if y["new_event"]], [1000, 3000])
        self.assertTrue(yawns[6]["frequent"])
        self.assertEqual((yawns[10]["state"], yawns[10]["count"]), ("unknown", 1))
        self.assertEqual(yawns[-1]["count"], 0)
        self.assertEqual(data["starts"], [5, 6])

    def test_low_confidence_yawn_uses_same_score_as_warning_preview(self):
        rows = [sample(t, ("open_eye", "yawning")) for t in (0, 100, 200)]
        rows[1]["fatigue"]["detections"][1]["confidence"] = .69
        self.write(rows)
        self.cli(*FLAGS, *YAWN_FLAGS).check_returncode()
        data = embedded(self.output)
        self.assertEqual([r["state"] for r in data["yawns"]], ["pending", "unknown", "pending"])
        self.assertEqual([r["closed_eye"]["state"] for r in data["rows"]], ["clear"] * 3)

    def test_yawn_thresholds_require_monitor_and_a_complete_positive_set(self):
        self.write([sample(0)])
        incomplete = [YAWN_FLAGS[:i] + YAWN_FLAGS[i + 2:] for i in range(0, len(YAWN_FLAGS), 2)]
        for args in incomplete + [[*YAWN_FLAGS[:-1], "0"]]:
            with self.subTest(args=args):
                self.assertEqual(self.cli(*FLAGS, *args).returncode, 2)
                self.assertFalse(self.output.exists())
        self.assertEqual(self.cli(*YAWN_FLAGS, monitor=False).returncode, 2)
        self.assertFalse(self.output.exists())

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
        rejected = self.cli(*FLAGS, monitor=False)
        self.assertEqual(rejected.returncode, 2)
        self.assertFalse(self.output.exists())
        self.write([sample(0)])
        self.cli(*FLAGS[:-1], "0").check_returncode()
        self.assertEqual(embedded(self.output)["thresholds"]["min_score"], 0)
