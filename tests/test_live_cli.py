"""Exercise the live warning CLI with synthetic frames and no camera or model access."""
from contextlib import contextmanager, ExitStack, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src import live
from src.distraction.demo import observations
from src.ui.warnings import render
from test_warning_ui import embedded


class LiveCLITest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        self.fatigue = root / "fatigue.pt"
        self.distraction = root / "distraction.pt"
        self.fatigue.touch()
        self.distraction.touch()
        self.output = root / "預警.jsonl"
        self.face = np.zeros((8, 8, 3), dtype=np.uint8)
        self.body = np.ones_like(self.face)
        self.closed = False
        _, distracted, missing = observations(None)

        def eyes(frame, time):
            if frame is not None:
                self.assertIs(frame, self.face)
            boxes = [dict(label="closed_eye", confidence=.95)] if frame is not None else None
            return dict(timestamp_ms=time, valid=frame is not None, detections=boxes)

        def action(frame, time):
            if frame is not None:
                self.assertIs(frame, self.body)
            return dict(missing if frame is None else distracted, timestamp_ms=time)

        @contextmanager
        def cameras(front, side):
            self.assertEqual((front, side), (0, 1))
            try:
                yield object(), object()
            finally:
                self.closed = True

        self.load = stack.enter_context(patch.object(live, "load_predictors", return_value=(eyes, action)))
        self.open = stack.enter_context(patch.object(live, "open_pair", side_effect=cameras))
        self.read = stack.enter_context(patch.object(live, "read_pair"))
        self.read.side_effect = [((t, self.face), (t + 10, self.body)) for t in (9000, 9100, 9200)]

    def cli(self, **options):
        args = dict(front=0, side=1, samples=3, tolerance_ms=10, fatigue=self.fatigue,
                    distraction=self.distraction, eye_ms=100, distraction_ms=200,
                    max_gap_ms=150, min_score=.7, output=self.output)
        args.update(options)
        argv = ["live"]
        for key, value in args.items():
            argv.extend(["--" + key.replace("_", "-"), str(value)])
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return live.main()

    def test_relative_clocks_thresholds_and_html_handoff(self):
        self.assertEqual(self.cli(), 0)
        self.load.assert_called_once_with(self.fatigue, self.distraction)
        self.assertEqual(self.read.call_count, 3)
        self.assertTrue(self.closed)
        rows = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["timestamp_ms"] for r in rows], [0, 100, 200])
        self.assertEqual([r["distraction"]["timestamp_ms"] for r in rows], [10, 110, 210])
        self.assertEqual([r["closed_eye"]["state"] for r in rows], ["pending", "warning", "warning"])
        self.assertEqual([r["distraction"]["state"] for r in rows], ["pending", "pending", "warning"])
        page = self.output.with_suffix(".html")
        render(self.output, page)
        self.assertEqual(embedded(page), {"example": False, "rows": rows})

    def test_unreadable_or_late_pairs_never_count_as_synchronized(self):
        self.read.side_effect = [((9000, None), (9005, self.body)),
                                 ((9100, self.face), (9105, None)),
                                 ((9200, self.face), (9211, self.body))]
        self.assertEqual(self.cli(), 1)
        self.assertTrue(self.closed)
        self.assertEqual(self.read.call_count, 3)

    def test_invalid_options_and_existing_output_do_not_open_cameras(self):
        for options in (dict(eye_ms=0), dict(distraction_ms=-1), dict(max_gap_ms=0),
                        dict(tolerance_ms=-1), dict(samples=0), dict(min_score=1.1)):
            with self.subTest(options=options), self.assertRaises(SystemExit) as error:
                self.cli(**options)
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(self.output.exists())
        self.output.write_bytes(b"existing")
        with self.assertRaises(SystemExit) as error:
            self.cli()
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(self.output.read_bytes(), b"existing")
        self.open.assert_not_called()

    def test_inference_failure_closes_pair_and_removes_partial_output(self):
        eyes, action = self.load.return_value

        def fail_second(frame, time):
            if time == 100:
                raise RuntimeError("synthetic inference failure")
            return eyes(frame, time)

        self.load.return_value = (fail_second, action)
        with self.assertRaises(SystemExit) as error:
            self.cli()
        self.assertEqual(error.exception.code, 2)
        self.assertTrue(self.closed)
        self.assertFalse(self.output.exists())
