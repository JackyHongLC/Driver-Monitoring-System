import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.distraction import build_engine
from src.distraction.deployment import manifest, manifest_path, sha256
from src.distraction.jetson import BUILD_FLAGS


class EngineBuildTest(unittest.TestCase):
    """Exercise file handling and tool invocation without a board or a real engine."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.model = root / "測試 model.onnx"
        self.model.write_bytes(b"synthetic source")
        self.save_manifest()
        self.output = root / "new build"
        self.tool = {"binary": "trtexec", "flags": dict.fromkeys(BUILD_FLAGS, True),
                     "build_only_flag": "--skipInference"}
        environment = patch.object(build_engine, "inspect_environment",
                                   return_value={"trtexec": self.tool, "review": []})
        environment.start()
        self.addCleanup(environment.stop)

    def save_manifest(self):
        manifest_path(self.model).write_text(json.dumps(manifest(self.model, "sam_dd")), encoding="utf-8")

    def cli(self, *options):
        args = ["build_engine", str(self.model), "--profile", "sam_dd", *options]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()) as stdout:
            build_engine.main()
        return json.loads(stdout.getvalue())

    @staticmethod
    def fake_tool(command, stdout, stderr):
        stdout.write(b"simulated build log")
        engine = Path(command[2].split("=", 1)[1])
        engine.write_bytes(b"synthetic engine")
        return subprocess.CompletedProcess(command, 0)

    def test_default_checks_without_building(self):
        with patch.object(subprocess, "run") as run:
            self.assertEqual(self.cli()["action"], "check_only")
            run.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_wrong_model_profile_or_missing_option_stops_before_build(self):
        with self.assertRaises(ValueError):
            build_engine.prepare(self.model, "state_farm")
        self.tool["flags"]["--fp16"] = False
        with self.assertRaises(ValueError):
            build_engine.prepare(self.model, "sam_dd")
        self.tool["flags"]["--fp16"] = True
        self.tool["build_only_flag"] = None
        with self.assertRaises(ValueError):
            build_engine.prepare(self.model, "sam_dd")
        self.model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            build_engine.prepare(self.model, "sam_dd")

    def test_success_records_hashes_and_preserves_previous_run(self):
        self.tool["build_only_flag"] = "--buildOnly"
        with patch.object(subprocess, "run", side_effect=self.fake_tool) as run:
            result = self.cli("--build", str(self.output))
            command = run.call_args.args[0]
            self.assertEqual(command[:2], ["trtexec", f"--onnx={self.model.resolve()}"])
            self.assertTrue(command[2].startswith("--saveEngine="))
            self.assertEqual(command[3:], ["--fp16", "--buildOnly"])
            plan = build_engine.prepare(self.model, "sam_dd")
            with self.assertRaises(FileExistsError):
                build_engine.build(self.model, self.output, plan)
            self.assertEqual(run.call_count, 1)
        receipt = json.loads((self.output / "model.engine.json").read_text(encoding="utf-8"))
        self.assertEqual(receipt["source"]["onnx_sha256"], sha256(self.model))
        self.assertEqual(receipt["engine_sha256"], sha256(self.output / "model.engine"))
        self.assertEqual(result["engine_sha256"], receipt["engine_sha256"])
        self.assertFalse(receipt["inference_verified"])
        self.assertFalse(receipt["layer_precision_verified"])
        self.assertEqual((self.output / "model.engine.log").read_bytes(), b"simulated build log")

    def test_failure_keeps_log_without_publishing_engine(self):
        def simulate(command, stdout, stderr):
            result = self.fake_tool(command, stdout, stderr)
            engine = Path(command[2].split("=", 1)[1])
            if case == "error":
                result.returncode = 1
            elif case == "empty":
                engine.write_bytes(b"")
            elif case == "missing":
                engine.unlink()
            else:
                self.model.write_bytes(b"replacement")
                self.save_manifest()
            return result

        for case in ("error", "empty", "missing", "changed_source"):
            target = self.output / case
            plan = build_engine.prepare(self.model, "sam_dd")
            with self.subTest(case=case), patch.object(subprocess, "run", side_effect=simulate):
                with self.assertRaises(ValueError):
                    build_engine.build(self.model, target, plan)
                self.assertEqual(list(target.iterdir()), [target / "model.engine.log"])
