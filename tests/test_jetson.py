import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.distraction import jetson


HELP = ("TensorRT.trtexec [TensorRT v100300]\n"
        "  --onnx=<file>  Input\n  --saveEngine=<file>  Output\n  --fp16  Allow FP16\n"
        "  --skipInference  Build only\n")


class JetsonTest(unittest.TestCase):
    def inspect(self, compatible="nvidia,p3768-0000+p3767-0005", help_text=HELP):
        files = {"model": b"NVIDIA Jetson Orin Nano Developer Kit\0",
                 "compatible": (compatible + "\0nvidia,tegra234\0").encode(),
                 "nv_tegra_release": b"# R36 (release), REVISION: 4.4\n"}
        with patch.object(Path, "read_bytes", lambda path: files[path.name]), \
                patch.object(jetson.platform, "system", return_value="Linux"), \
                patch.object(jetson.platform, "machine", return_value="aarch64"), \
                patch.object(jetson, "package_versions", return_value={}), \
                patch.object(jetson.shutil, "which", return_value="/usr/bin/trtexec"), \
                patch.object(jetson.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, help_text)
            data = jetson.inspect_environment()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0], ["/usr/bin/trtexec", "--help"])
            return data

    def test_environment_only_never_claims_inference(self):
        data = self.inspect()
        self.assertEqual(data["review"], [])
        self.assertEqual(data["module_ids"], ["p3767-0005"])
        self.assertEqual(data["trtexec"]["banner_version"], "v100300")
        self.assertNotIn("\0", data["device_tree_model"])
        self.assertFalse(data["engine_built_by_check"])
        self.assertFalse(data["inference_tested_by_check"])

    def test_carrier_name_does_not_identify_module(self):
        for compatible in ("nvidia,p3768-0000", "nvidia,p3768-0000+p3767-0001",
                           "nvidia,p3767-0003\0nvidia,p3767-0004"):
            self.assertTrue(self.inspect(compatible)["review"])

    def test_removed_flag_in_prose_does_not_count(self):
        data = self.inspect(help_text=HELP.replace("--fp16  Allow FP16", "Removed --fp16\n  --fp16Extra"))
        self.assertFalse(data["trtexec"]["flags"]["--fp16"])
        self.assertIn("--fp16", data["review"][0])

    def test_build_only_option_depends_on_local_help(self):
        legacy = self.inspect(help_text=HELP.replace("--skipInference", "--buildOnly"))
        self.assertEqual(legacy["trtexec"]["build_only_flag"], "--buildOnly")
        missing = self.inspect(help_text=HELP.replace("--skipInference", "--other"))
        self.assertIsNone(missing["trtexec"]["build_only_flag"])
        self.assertTrue(missing["review"])

    def test_missing_or_broken_tool_is_unknown(self):
        with patch.object(jetson.shutil, "which", return_value=None):
            self.assertEqual(jetson.inspect_trtexec()["status"], "not_found")
        with patch.object(jetson.shutil, "which", return_value="trtexec"), \
                patch.object(jetson.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 1, HELP)
            self.assertIsNone(jetson.inspect_trtexec()["flags"])
            run.side_effect = subprocess.TimeoutExpired("trtexec", 15)
            self.assertEqual(jetson.inspect_trtexec()["status"], "timeout")

    def test_package_query_keeps_only_installed_versions(self):
        rows = ("libnvinfer10\thold ok installed\t10.0\n"
                "nvidia-jetpack\tdeinstall ok config-files\t6.0\n")
        with patch.object(jetson.shutil, "which", return_value="dpkg-query"), \
                patch.object(jetson.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, rows)):
            self.assertEqual(jetson.package_versions(), {"libnvinfer10": "10.0"})

    def test_cli_without_site_packages_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            report = Path(tmp) / "results" / "環境.json"
            command = [sys.executable, "-S", "-X", "utf8", "-m", "src.distraction.jetson",
                       "--report", str(report)]
            result = subprocess.run(command, capture_output=True)
            original = report.read_bytes()
            data = json.loads(original)
            self.assertEqual(data, json.loads(result.stdout))
            self.assertEqual(result.returncode, int(bool(data["review"])))
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)
            self.assertEqual(report.read_bytes(), original)
