"""Offline dual-view observations through warning timers to the HTML payload."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from src.distraction.demo import observations
from src.ui.warnings import example_rows, render
from src.warning.replay import preview


def embedded(path):
    html = path.read_text(encoding="utf-8")
    return json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])


class WarningUITest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "預警.jsonl"
        self.output = Path(tmp.name) / "展示.html"

    def test_example_includes_warning_recovery_and_both_missing_states(self):
        subprocess.run([sys.executable, "-S", "-m", "src.ui.warnings", "--output", str(self.output)],
                       check=True, capture_output=True)
        payload = embedded(self.output)
        self.assertIs(payload["example"], True)
        self.assertEqual(payload["rows"], example_rows())
        self.assertEqual(payload["starts"], [5, 6])
        self.assertEqual(payload["start_channels"], [["closed_eye"], ["distraction"]])
        self.assertEqual(payload["warning_counts"], {"closed_eye": 1, "distraction": 1})
        states = [tuple(row[key]["state"] if row[key] is not None else None
                        for key in ("closed_eye", "distraction")) for row in payload["rows"]]
        warning = states.index(("warning", "warning"))
        self.assertIn(("clear", "clear"), states[warning + 1:])
        self.assertTrue(any("unknown" in pair for pair in states))
        self.assertTrue(any(pair.count(None) == 1 for pair in states))

    def test_local_replay_keeps_each_camera_clock_and_timer(self):
        side = list(observations(None))[1]
        rows = []
        for time in (0, 100, 200):
            face = dict(timestamp_ms=time, valid=True, detections=[dict(label="closed_eye", confidence=.9)])
            rows.append(dict(timestamp_ms=time, skew_ms=5, fatigue=face,
                             distraction=dict(side, timestamp_ms=time + 5)))
        warnings = list(preview(rows, eye_ms=100, distraction_ms=200, max_gap_ms=100, min_score=.75))
        self.source.write_text("\n".join(map(json.dumps, warnings)), encoding="utf-8")
        render(self.source, self.output)
        payload = embedded(self.output)
        self.assertIs(payload["example"], False)
        self.assertEqual(payload["rows"], warnings)
        self.assertEqual(payload["starts"], [1, 2])
        self.assertEqual(payload["rows"][1]["closed_eye"]["state"], "warning")
        self.assertEqual(payload["rows"][1]["distraction"]["state"], "pending")
        self.assertEqual(payload["rows"][2]["distraction"]["timestamp_ms"], 205)
        self.assertEqual(payload["rows"][2]["distraction"]["elapsed_ms"], 200)

    def test_same_row_alerts_and_unpaired_placeholders_have_one_jump_target(self):
        _, distracted, missing = observations(None)
        rows = []
        for time in (0, 100, 150, 200, 250):
            boxes = None if time == 200 else [dict(label="closed_eye", confidence=.9)]
            face = dict(timestamp_ms=time, valid=boxes is not None, detections=boxes)
            side = dict(missing if time == 150 else distracted, timestamp_ms=time)
            skew = None if time in (150, 200) else 0
            rows.append(dict(timestamp_ms=time, skew_ms=skew, fatigue=face, distraction=side))
        warnings = list(preview(rows, eye_ms=100, distraction_ms=100, max_gap_ms=100, min_score=.75))
        self.assertIsNone(warnings[2]["distraction"])
        self.assertIsNone(warnings[3]["closed_eye"])
        self.source.write_text("\n".join(map(json.dumps, warnings)), encoding="utf-8")
        render(self.source, self.output)
        data = embedded(self.output)
        self.assertEqual(data["starts"], [1])
        self.assertEqual(data["start_channels"], [["closed_eye", "distraction"]])
        self.assertEqual(data["warning_counts"], {"closed_eye": 1, "distraction": 1})

    def test_invalid_rows_never_publish_html(self):
        rows = example_rows()
        row = next(r for r in rows if r["closed_eye"] is not None)
        injected = dict(row, closed_eye=dict(row["closed_eye"], state="</script><script>alert(1)</script>"))
        backwards = "\n".join(map(json.dumps, rows[:2][::-1]))
        for text in ("", "{}", json.dumps(row) + "\n{", json.dumps(injected), backwards):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.source.write_text(text, encoding="utf-8")
                render(self.source, self.output)
            self.assertFalse(self.output.exists())

    def test_existing_output_is_untouched(self):
        self.output.write_bytes(b"previous report")
        with self.assertRaises(FileExistsError):
            render(None, self.output)
        self.assertEqual(self.output.read_bytes(), b"previous report")
