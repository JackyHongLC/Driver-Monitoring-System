import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.distraction import benchmark_engine as bench
from src.distraction.deployment import manifest_path, model_spec, sha256


def synthetic_trace():
    # The second transfer overlaps the first inference. The total window is 12 ms.
    return [
        dict(startH2dMs=999, startComputeMs=1000, endD2hMs=1004,
             h2dMs=1, computeMs=3, d2hMs=1, latencyMs=5),
        dict(startH2dMs=1003, startComputeMs=1004, endD2hMs=1011,
             h2dMs=1, computeMs=6, d2hMs=1, latencyMs=8),
    ]


class TimingTest(unittest.TestCase):
    def test_overlap_and_percentiles(self):
        result = bench.summarize(synthetic_trace(), 1000)
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["elapsed_ms"], 12)
        self.assertAlmostEqual(result["engine_fps"], 2000 / 12)
        timings = result["timings_ms"]
        self.assertEqual(timings["computeMs"]["p50"], 4.5)
        self.assertAlmostEqual(timings["latencyMs"]["p95"], 7.85)
        self.assertAlmostEqual(timings["latencyMs"]["p99"], 7.97)
        self.assertEqual(timings["h2dMs"]["mean"], 1)
        single = bench.summarize(synthetic_trace()[:1], 1000)
        self.assertEqual(single["timings_ms"]["computeMs"]["p99"], 3)

    def test_invalid_trace(self):
        for trace in ([], {}, [{}], synthetic_trace()[::-1]):
            with self.assertRaises(ValueError):
                bench.summarize(trace, 1000)
        for key, value in (("startComputeMs", 999), ("endD2hMs", 998), ("latencyMs", 7),
                           ("computeMs", float("nan")), ("h2dMs", -1), ("d2hMs", True)):
            trace = synthetic_trace()
            trace[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.summarize(trace, 1000)


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.engine = self.root / "測試 model.engine"
        self.engine.write_bytes(b"synthetic engine")
        self.output = self.root / "run 01"
        self.tensor = self.root / "000000.f32"
        self.tensor.write_bytes(bytes(3 * 224 * 224 * 4))
        spec = model_spec("a" * 64, "state_farm")
        manifest_path(self.engine).write_text(json.dumps({
            "source": spec, "engine_sha256": sha256(self.engine),
        }), encoding="utf-8")
        (self.root / "reference.json").write_text(json.dumps({
            "profile": spec["profile"], "codes": spec["codes"], "onnx_sha256": spec["onnx_sha256"],
            "passed": True, "count": 1, "samples": [
                {"input_sha256": sha256(self.tensor), "within_tolerance": True},
            ],
        }), encoding="utf-8")
        environment = patch.object(bench, "inspect_environment",
                                   return_value={"trtexec": {"binary": "trtexec"}})
        environment.start()
        self.addCleanup(environment.stop)

    def simulate(self, command, cwd, stdout, **kwargs):
        self.assertIn(f"--loadEngine={self.engine.resolve()}", command)
        self.assertIn("--loadInputs=image:input.f32", command)
        self.assertIn("--warmUp=1000", command)
        self.assertIn("--duration=10", command)
        self.assertEqual((Path(cwd) / "input.f32").read_bytes(), self.tensor.read_bytes())
        trace = next(s.split("=", 1)[1] for s in command if s.startswith("--exportTimes="))
        (Path(cwd) / trace).write_text(json.dumps(synthetic_trace()), encoding="utf-8")
        stdout.write(b"simulated log")
        return subprocess.CompletedProcess(command, 0)

    def run_benchmark(self):
        return bench.benchmark(self.engine, self.root, self.output, 1000, 10)

    def test_cli_preserves_evidence_and_refuses_overwrite(self):
        args = ["benchmark_engine", str(self.engine), str(self.root), "--output", str(self.output)]
        with patch("sys.argv", args), patch.object(subprocess, "run", side_effect=self.simulate) as run:
            with redirect_stdout(io.StringIO()):
                bench.main()
            with self.assertRaises(FileExistsError):
                self.run_benchmark()
            run.assert_called_once()
        report = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(report["trace_sha256"], sha256(self.output / "times.json"))
        self.assertEqual(report["input_sha256"], sha256(self.tensor))
        self.assertEqual(report["engine_sha256"], sha256(self.engine))
        self.assertEqual(report["count"], 2)
        self.assertEqual((self.output / "trtexec.log").read_bytes(), b"simulated log")
        self.assertFalse(list(self.output.rglob("*.f32")))

    def test_corrupt_input_stops_before_execution(self):
        self.tensor.write_bytes(b"bad")
        with patch.object(subprocess, "run") as run, self.assertRaises(ValueError):
            self.run_benchmark()
        run.assert_not_called()

    def test_failed_tool_keeps_log_only(self):
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 1)):
            with self.assertRaisesRegex(ValueError, "trtexec"):
                self.run_benchmark()
        self.assertEqual([p.name for p in self.output.iterdir()], ["trtexec.log"])

    def test_changed_engine_cannot_publish_summary(self):
        def replace_engine(*args, **kwargs):
            result = self.simulate(*args, **kwargs)
            self.engine.write_bytes(b"changed")
            return result

        with patch.object(subprocess, "run", side_effect=replace_engine), self.assertRaises(ValueError):
            self.run_benchmark()
        self.assertFalse((self.output / "summary.json").exists())
