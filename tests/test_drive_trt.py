"""Test app routing without requiring CUDA or sound hardware."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src import alert_audio
from src.dashboard import parse_options
from src.drive_trt import dashboard_engines, digest, SPECS


class EngineSelection(unittest.TestCase):
    def test_verified_triple_and_roles(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for role in SPECS:
                file = root/(role+'.engine')
                file.write_bytes(role.encode())
                meta = dict(role=role, sha256=digest(file), format='.engine', fp16_requested=True)
                file.with_suffix('.engine.json').write_text(json.dumps(meta))
            options = parse_options(['--trt-dir',temp])
            self.assertEqual(options.device,'cuda:0')
            self.assertEqual(options.fatigue.name,'front.engine')
            self.assertEqual(options.pose_det.name,'objects.engine')
            self.assertEqual(options.pose_model.name,'skeleton.engine')
            self.assertEqual(options.distraction_backend,'yolo-pose')
            file.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                dashboard_engines(root)
            file.write_bytes(role.encode())
            meta['role']='front'
            file.with_suffix('.engine.json').write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                dashboard_engines(root)

    def test_default_unchanged(self):
        options=parse_options([])
        self.assertIsNone(options.trt_dir)
        self.assertEqual(options.pose_model.name,'yolo11n-pose.pt')


class AlertAudio(unittest.TestCase):
    @patch('src.alert_audio.subprocess.run')
    @patch('src.alert_audio.outputs',return_value=[{'id':'speaker'}])
    def test_routes(self, outputs, run):
        self.assertEqual(alert_audio.play(dict(sink='missing',level=2))['status'],'unavailable')
        run.assert_not_called()
        for level,sink in [(2,''),(3,'speaker')]:
            self.assertEqual(alert_audio.play(dict(sink=sink,level=level))['status'],'played')
            self.assertEqual('--device=speaker' in run.call_args.args[0],bool(sink))
            self.assertEqual(run.call_args.kwargs['input'],alert_audio.samples(level))
        self.assertGreater(len(alert_audio.samples(3)),len(alert_audio.samples(2)))
        run.side_effect=OSError('missing audio server')
        self.assertEqual(alert_audio.play(dict(sink='',level=2))['status'],'unavailable')

    def test_red_is_a_continuous_rising_tone(self):
        from array import array
        pcm = array('h', alert_audio.samples(3))
        self.assertEqual(len(pcm), round(1.2 * alert_audio.RATE))
        block = alert_audio.RATE // 10
        counts = []
        for i in range(0, len(pcm), block):
            part = pcm[i:i+block]
            self.assertGreater(max(part), 4500)
            self.assertLessEqual(max(map(abs, part)), 5000)
            counts.append(sum(a < 0 <= b for a,b in zip(part, part[1:])))
        self.assertGreater(counts[-1] - counts[0], 28)
        self.assertEqual(len(alert_audio.samples(2)), 2 * round(.46 * alert_audio.RATE))

    def test_reject_silent_or_invalid_requests(self):
        for data in [None, {}, dict(sink='',level=1), dict(sink=3,level=3),dict(sink='',level=2,other='')]:
            with self.assertRaises(ValueError):
                alert_audio.play(data)
