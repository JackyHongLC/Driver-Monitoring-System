import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from src.distraction.demo import observations, prepare, render


def embedded(path):
    html = path.read_text(encoding="utf-8")
    return json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])


class DemoTest(unittest.TestCase):
    def test_example_runs_without_installed_packages(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "展示" / "example.html"
            subprocess.run([sys.executable, "-S", "-m", "src.distraction.demo", "--output", str(output)],
                           check=True, capture_output=True)
            data = embedded(output)
            self.assertTrue(data["example"])
            self.assertEqual(data["profile"], "state_farm")
            self.assertEqual(data["frames"][1][1][1], 0.82)
            self.assertEqual(data["frames"][2], [200, None])
            with self.assertRaises(FileExistsError):
                render(None, output)

    def test_local_rows_keep_order_but_drop_unrelated_fields(self):
        rows = list(observations(None))
        rows[0]["private"] = "</script>private detail"
        rows[0]["probabilities"] = dict(reversed(rows[0]["probabilities"].items()))
        rows.append(dict(rows[0], timestamp_ms=500))
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "private.jsonl"
            output = source.with_suffix(".html")
            source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            render(source, output)
            self.assertNotIn("private", output.read_text(encoding="utf-8"))
            data = embedded(output)
            self.assertFalse(data["example"])
            self.assertEqual(data["frames"][0][1][0], 0.91)
            self.assertEqual(data["frames"][-1], [500, data["frames"][0][1]])

    def test_only_missing_keeps_profile_unknown(self):
        data = prepare([list(observations(None))[-1]], example=False)
        self.assertIsNone(data["profile"])
        self.assertEqual(data["frames"], [[200, None]])

    def test_inconsistent_observations_are_rejected(self):
        normal, other, missing = observations(None)
        bad = [
            [], [normal, normal], [other, normal], [dict(normal, timestamp_ms=True)],
            [dict(missing, label=normal["label"])], [dict(normal, confidence=0.5)],
            [dict(normal, label="喝水")], [dict(normal, class_id="c1")],
            [dict(normal, probabilities={})],
            [dict(normal, probabilities=dict(normal["probabilities"], c1=float("nan")))],
            [dict(normal, probabilities=dict(normal["probabilities"], c1=0.1))],
        ]
        for rows in bad:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                prepare(rows, example=False)

    def test_invalid_jsonl_reports_line_without_creating_output(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "broken.jsonl"
            output = source.with_suffix(".html")
            source.write_text(json.dumps(next(observations(None))) + "\n{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "第 2 行"):
                render(source, output)
            self.assertFalse(output.exists())
