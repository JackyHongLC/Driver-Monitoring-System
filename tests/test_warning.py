"""Synthetic dual-view observations. No model, video or camera needed."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.distraction.demo import observations
from src.distraction.deployment import PROFILES
from src.warning.replay import main, preview


OPTIONS = dict(eye_ms=200, distraction_ms=300, max_gap_ms=100, min_score=.75)
SAMPLES = list(observations(None))


def sample(time, eyes=("closed_eye",), action=1, skew=0):
    boxes = None if eyes is None else [dict(label=name, confidence=.9) for name in eyes]
    front = dict(timestamp_ms=time, valid=eyes is not None, detections=boxes)
    side = dict(SAMPLES[action], timestamp_ms=time + (skew or 0))
    return dict(timestamp_ms=time, skew_ms=skew, fatigue=front, distraction=side)


def run(rows, **options):
    return list(preview(rows, **(OPTIONS | options)))


class WarningTest(unittest.TestCase):
    def test_independent_thresholds_recovery_and_source_clocks(self):
        rows = [sample(t, skew=5) for t in (0, 100, 200, 300)]
        rows.append(sample(400, ("open_eye",), 0, 5))
        data = run(rows)
        self.assertEqual([r["closed_eye"]["state"] for r in data],
                         ["pending", "pending", "warning", "warning", "clear"])
        self.assertEqual([r["distraction"]["state"] for r in data],
                         ["pending", "pending", "pending", "warning", "clear"])
        self.assertEqual(data[3]["distraction"]["timestamp_ms"], 305)
        self.assertEqual(data[3]["distraction"]["elapsed_ms"], 300)

    def test_missing_mixed_or_unobserved_eyes_do_not_mean_clear(self):
        for eyes in (None, (), ("yawning",), ("open_eye", "closed_eye")):
            data = run([sample(0), sample(100, eyes), sample(200)])
            self.assertEqual(data[1]["closed_eye"]["state"], "unknown")
            self.assertEqual(data[2]["closed_eye"]["elapsed_ms"], 0)
            self.assertEqual(data[2]["distraction"]["elapsed_ms"], 200)

    def test_low_scores_and_unreadable_side_interrupt_evidence(self):
        data = run([sample(0), sample(100, action=2), sample(200)])
        self.assertEqual(data[1]["distraction"]["state"], "unknown")
        self.assertEqual(data[2]["distraction"]["elapsed_ms"], 0)
        self.assertEqual(data[2]["closed_eye"]["state"], "warning")
        low = run([sample(0)], min_score=.95)[0]
        self.assertEqual([low[k]["state"] for k in ("closed_eye", "distraction")], ["unknown"] * 2)

    def test_different_fps_and_timeout(self):
        data = run([sample(0), sample(50, action=2, skew=None), sample(100),
                    sample(150, eyes=None, skew=None), sample(200), sample(301)])
        self.assertIsNone(data[1]["distraction"])
        self.assertIsNone(data[3]["closed_eye"])
        for key in ("closed_eye", "distraction"):
            self.assertEqual(data[4][key]["elapsed_ms"], 200)
            self.assertEqual(data[5][key]["elapsed_ms"], 0)

    def test_sam_dd_normal_and_mixed_profiles(self):
        row = sample(100, action=0)
        codes, names = PROFILES["sam_dd"]
        side = row["distraction"]
        side.update(class_id=codes[0], label=names[0], probabilities=dict(zip(codes, side["probabilities"].values())))
        self.assertEqual(run([row])[0]["distraction"]["state"], "clear")
        with self.assertRaises(ValueError):
            run([sample(0), row])

    def test_unpaired_provenance_and_legacy_fallback(self):
        failed = sample(100, eyes=None, action=2, skew=None)
        old = run([failed])[0]
        self.assertEqual([old[k]["state"] for k in ("closed_eye", "distraction")], ["unknown"] * 2)
        side = run([dict(failed, unpaired_view="side")])[0]
        self.assertIsNone(side["closed_eye"])
        self.assertEqual(side["distraction"]["state"], "unknown")
        for row in (dict(failed, unpaired_view="other"), dict(sample(100), unpaired_view="front"),
                    dict(sample(100, eyes=None, skew=None), unpaired_view="front")):
            with self.assertRaises(ValueError):
                run([row])

    def test_invalid_input(self):
        for rows in ([], [sample(0), sample(0)], [sample(0, skew=None)],
                     [sample(0, ("other",))], [sample(0) | {"skew_ms": 9}]):
            with self.assertRaises(ValueError):
                run(rows)
        for options in (dict(eye_ms=0), dict(max_gap_ms=-1), dict(min_score=float("nan"))):
            with self.assertRaises(ValueError):
                run([sample(0)], **options)

    def test_cli_removes_partial_file_and_preserves_existing_file(self):
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "in.jsonl", Path(tmp) / "out.jsonl"
            args = ["replay", str(source), "--output", str(output), "--eye-ms", "200",
                    "--distraction-ms", "300", "--max-gap-ms", "100", "--min-score", ".75"]
            line = json.dumps(sample(0)) + "\n"
            with patch("sys.argv", args), redirect_stderr(io.StringIO()):
                source.write_text(line + "bad", encoding="utf-8")
                with self.assertRaises(SystemExit):
                    main()
                self.assertFalse(output.exists())
                source.write_text(line, encoding="utf-8")
                main()
                expected = output.read_bytes()
                self.assertEqual(json.loads(expected), run([sample(0)])[0])
                with self.assertRaises(SystemExit):
                    main()
                self.assertEqual(output.read_bytes(), expected)
