import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src import orin_build


class OrinBuildTest(unittest.TestCase):
    def test_only_publish_after_both_builds_and_comparison(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "orin"
            with patch.object(orin_build, "inspect_environment", return_value={"review": []}), \
                    patch.object(orin_build, "verify_front"), patch.object(orin_build, "verify_side"), \
                    patch.object(Path, "is_file", return_value=True), \
                    patch.object(subprocess, "run") as run:
                run.side_effect = [None, None, None, subprocess.CalledProcessError(1, "compare")]
                with self.assertRaises(subprocess.CalledProcessError):
                    orin_build.build(output)
                self.assertFalse(output.exists())
                run.reset_mock(side_effect=True)
                orin_build.build(output)
                self.assertTrue(output.is_dir())
                self.assertEqual([call.args[0][2] for call in run.call_args_list[1:]], [
                    "src.fatigue.deploy", "src.distraction.build_engine", "src.distraction.compare_engine"])
                with self.assertRaises(FileExistsError):
                    orin_build.build(output)

    def test_wrong_host_never_starts_build(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "orin"
            with patch.object(orin_build, "inspect_environment", return_value={"review": ["wrong host"]}), \
                    self.assertRaisesRegex(ValueError, "wrong host"):
                orin_build.build(output)
            self.assertFalse(output.exists())
