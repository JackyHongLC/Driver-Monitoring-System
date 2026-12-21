"""Synthetic monitor JSONL through the offline yawn counter. No models or cameras."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.warning.yawns import main
from test_warning import sample


def side_only(time):
    return dict(sample(time, eyes=None, skew=None), unpaired_view="side")


class YawnsCLITest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "雙路.jsonl"
        self.output = Path(tmp.name) / "哈欠.jsonl"

    def cli(self):
        args = ["yawns", str(self.source), "--min-yawn-ms", "100", "--separation-ms", "100",
                "--max-gap-ms", "100", "--window-ms", "1000", "--min-count", "2",
                "--min-score", "0.7", "--output", str(self.output)]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            main()

    def test_two_events_with_side_placeholder_and_sustained_yawn(self):
        rows = [sample(t, eyes=("open_eye",) if t in (300, 400) else ("yawning",), skew=5)
                for t in range(0, 701, 100)]
        rows.insert(1, side_only(50))
        self.source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        self.cli()
        result = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["timestamp_ms"] for r in result], list(range(0, 701, 100)))
        self.assertEqual([r["timestamp_ms"] for r in result if r["new_event"]], [100, 600])
        self.assertEqual([r["count"] for r in result], [0, 1, 1, 1, 1, 1, 2, 2])
        self.assertEqual([r["frequent"] for r in result], [False] * 6 + [True] * 2)

    def test_bad_line_or_no_front_samples_leaves_no_output(self):
        for text in (json.dumps(sample(0)) + "\n{", json.dumps(side_only(50))):
            with self.subTest(text=text):
                self.source.write_text(text, encoding="utf-8")
                with self.assertRaises(SystemExit) as error:
                    self.cli()
                self.assertEqual(error.exception.code, 2)
                self.assertFalse(self.output.exists())

    def test_existing_output_is_preserved(self):
        self.source.write_text(json.dumps(sample(0)), encoding="utf-8")
        self.output.write_bytes(b"existing")
        with self.assertRaises(SystemExit) as error:
            self.cli()
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(self.output.read_bytes(), b"existing")
