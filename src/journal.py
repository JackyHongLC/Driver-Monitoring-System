"""Local event journal. Only dashboard capture sessions opt in to storage."""
from datetime import datetime
import sqlite3
from contextlib import closing
from uuid import uuid4
from threading import local
import cv2

NAMES = {'eyes': '持續閉眼', 'yawn': '打哈欠', 'side': '分心'}
NOTICE_MS = {'eyes': 300, 'lost': 500, 'sideLost': 500}


class Journal:
    def __init__(self, path):
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = path
        self._writer = local()
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS drives (
                  id TEXT PRIMARY KEY, started TEXT, source TEXT,
                  duration INTEGER, frames INTEGER, valid INTEGER);
                CREATE TABLE IF NOT EXISTS events (
                  id TEXT PRIMARY KEY, drive TEXT, kind TEXT, reason TEXT,
                  start INTEGER, last INTEGER, level INTEGER, warned INTEGER,
                  escalated INTEGER);
                CREATE TABLE IF NOT EXISTS photos (id TEXT PRIMARY KEY, jpeg BLOB NOT NULL);
                CREATE INDEX IF NOT EXISTS by_drive ON events(drive);
            """)
        path.chmod(0o600)

    def read(self, photo=None, drive=None):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            if photo:
                row = db.execute('SELECT jpeg FROM photos WHERE id=?', (photo,)).fetchone()
                return row[0] if row else None
            if not drive:
                return [dict(row) for row in db.execute(
                    'SELECT * FROM drives ORDER BY rowid DESC')]
            return [dict(row) for row in db.execute("""
                SELECT id,kind,reason,start,last,level,warned,escalated,
                       EXISTS (SELECT 1 FROM photos WHERE photos.id=events.id) AS saved
                FROM events WHERE drive=? ORDER BY start""", (drive,))]

    def session(self, source, gap):
        return Recording(self, source, gap)

    def writer(self):
        # The dashboard serializes all updates on one long-lived worker.
        # Readers have their own short-lived connections. Keep FULL durability.
        if not hasattr(self._writer, "db"):
            db = sqlite3.connect(self.path, timeout=.1)
            try:
                db.execute("PRAGMA journal_mode=WAL").fetchone()
                db.execute("PRAGMA synchronous=FULL")
            except sqlite3.Error:
                db.close()
                raise
            self._writer.db = db
        return self._writer.db

    def close_writer(self):
        if hasattr(self._writer, "db"):
            self._writer.db.close()
            del self._writer.db


class Recording:
    def __init__(self, journal, source, gap):
        self.journal, self.source, self.gap = journal, source, gap
        self.id = uuid4().hex
        self.origin = self.previous = None
        self.active = {}

    def update(self, data, ms, images):
        if self.origin is None:
            self.origin = ms
            self.started = datetime.now().astimezone().isoformat(timespec='seconds')
        elif ms <= self.previous:
            raise ValueError("監測時間必須遞增")
        if self.previous is not None and ms - self.previous > self.gap:
            self.active.clear()
        self.previous = ms
        now = ms - self.origin
        progress, alerts = data['progress'], data['alerts']
        signals = {}
        if data['eye'] in ('閉眼', '持續閉眼'):
            signals['eyes'] = (NAMES['eyes'], 'eyes' in alerts, progress['eye_ms'])
        if data['mouth'] in ('疑似', '打哈欠'):
            signals['yawn'] = (NAMES['yawn'], 'yawn' in alerts, None)
        if data['behavior'] not in ('未啟用', '無法判讀', '正常駕駛'):
            signals['side'] = (data['behavior'], bool({'phone','distraction'} & set(alerts)),
                               progress['distraction_ms'])
        active = data.get('active_warnings', {})
        for view, kind in [('front', 'lost'), ('side', 'sideLost')]:
            metrics = data.get('metrics', {}).get(view)
            if metrics and metrics['missing_count']:
                reason = '正面眼睛無法判讀' if view == 'front' else '側面駕駛無法判讀'
                signals[kind] = (reason, False, metrics['missing_ms'])
        # Retain one event through brief recoveries, even as raw labels change.
        for kind, alert in active.items():
            signals[kind] = (alert['reason'], True, None)
        valid = all(v['valid'] for v in data['checks'].values())
        current = {}
        snapshots = {}
        for kind, (reason, warning, elapsed) in signals.items():
            old = self.active.get(kind)
            if old and (elapsed == 0 or (old['level'] >= 2 and not warning)):
                old = None
            event = dict(old) if old else dict(id=uuid4().hex, start=now, warned=None,
                                                 escalated=None, level=1, reason=reason)
            if warning and event['warned'] is None:
                event.update(warned=now, level=2, reason=reason)
                source = 'side' if kind in ('side', 'sideLost') else 'front'
                snapshots[event['id']] = images.get(source)
            if not active.get(kind, {}).get('held'):
                event['last'] = now
            if warning and event['level'] == 2 and event['last'] - event['warned'] >= 3000:
                event.update(escalated=now, level=3)
            current[kind] = event
        # Warnings still work if the disk is full or temporarily unavailable.
        self.active = current
        data['drive'] = self.id
        data['levels'] = {k: v['level'] for k, v in current.items()
                          if v['level'] > 1 or now - v['start'] >= NOTICE_MS.get(k, 0)}

        photos = {}
        for key, image in snapshots.items():
            if image is None:
                continue  # Disconnected camera, no snapshot exists.
            try:
                ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            except cv2.error:
                ok = False
            if ok:
                photos[key] = buf.tobytes()
            else:
                data['storage_error'] = True

        # Keep JPEGs separate to avoid rewriting them on every observation.
        with self.journal.writer() as db:
            db.execute("""INSERT INTO drives VALUES(?,?,?, ?,1,?)
                ON CONFLICT(id) DO UPDATE SET duration=excluded.duration,
                frames=frames+1, valid=valid+excluded.valid""",
                       (self.id, self.started,
                        self.source, now, int(valid)))
            for kind, level in data['levels'].items():
                event = current[kind]
                db.execute("""INSERT INTO events
                    (id,drive,kind,reason,start,last,level,warned,escalated)
                    VALUES(?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(id) DO UPDATE SET last=excluded.last, level=excluded.level,
                    reason=excluded.reason, warned=excluded.warned, escalated=excluded.escalated""",
                    (event['id'], self.id, kind, event['reason'], event['start'], event['last'],
                     level, event['warned'], event['escalated']))
            db.executemany("INSERT INTO photos VALUES(?,?)", photos.items())
