"""Optional Linux playback for local dashboard alerts without changing the system sink."""
from array import array
from functools import lru_cache
import json
import math
import shutil
import subprocess
from threading import Lock

_playing = Lock()
RATE = 24000


def outputs():
    if not shutil.which('paplay') or not shutil.which('pactl'):
        return []
    try:
        raw = subprocess.check_output(['pactl', '-f', 'json', 'list', 'sinks'],
                                      timeout=2, stderr=subprocess.DEVNULL)
        return [dict(id=s['name'], label=s['description'], muted=s['mute'])
                for s in json.loads(raw) if not s['name'].startswith('auto_null')]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return []


@lru_cache(maxsize=2)
def samples(level):
    # Short fade in/out avoids clicks. Peak below -15 dBFS.
    if level == 3:
        # One continuous 1.2 s sweep. Integrate frequency so phase never jumps.
        duration = 1.2
        pcm = array('h')
        for i in range(round(RATE * duration)):
            t = i / RATE
            env = min(1., t/.012, (duration-t)/.05)
            cycles = 880*t + (1240-880)*t*t/(2*duration)
            pcm.append(round(5000 * env * math.sin(2*math.pi*cycles)))
        return pcm.tobytes()
    notes = (590, 740)
    pcm = array('h')
    for freq in notes:
        n = int(RATE * .18)
        for i in range(n):
            env = min(1., i/(RATE*.012), (n-1-i)/(RATE*.05))
            pcm.append(round(5000 * env * math.sin(2*math.pi*freq*i/RATE)))
        pcm.extend([0] * int(RATE*.05))
    return pcm.tobytes()


def play(data):
    if not isinstance(data, dict) or set(data) != {'sink', 'level'}:
        raise ValueError('Invalid sound options')
    sink, level = data['sink'], data['level']
    if not isinstance(sink, str) or type(level) is not int or level not in (2, 3):
        raise ValueError('Invalid output or level')
    if not _playing.acquire(blocking=False):
        return {'status':'busy'}
    try:
        devices = outputs()
        if not devices or (sink and sink not in [d['id'] for d in devices]):
            return {'status':'unavailable'}
        cmd = ['paplay', '--raw', '--format=s16le', '--channels=1', '--rate='+str(RATE),
               '--client-name=DriveGuard', '--stream-name=DriveGuard-L'+str(level)]
        if sink:
            cmd.append('--device='+sink)
        try:
            subprocess.run(cmd, input=samples(level), timeout=3, check=True,
                           stderr=subprocess.DEVNULL)
            return {'status':'played'}
        except (OSError, subprocess.SubprocessError):
            return {'status':'unavailable'}
    finally:
        _playing.release()
