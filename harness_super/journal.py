"""Private single-writer journal. An admission survives a crash; a partial fork never commits."""

from __future__ import annotations

import fcntl
import json
import sqlite3
import time
import zlib
from pathlib import Path

from .working import encode


def read(directory):
    path = Path(directory).resolve() / "journal.sqlite"
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)


def events(db, kind=None):
    query = "SELECT id,kind,payload FROM events"
    params = ()
    if kind:
        query += " WHERE kind=?"
        params = (kind,)
    for i, k, payload in db.execute(query + " ORDER BY id", params):
        yield {"id": i, "type": k, "data": json.loads(payload)}


def snapshot(db, index=None):
    if index is None:
        row = db.execute("SELECT body FROM snapshots ORDER BY id DESC LIMIT 1").fetchone()
    else:
        row = db.execute("SELECT body FROM snapshots WHERE id=?", (index,)).fetchone()
    if row is None:
        raise ValueError("no such checkpoint")
    return json.loads(zlib.decompress(row[0]))


def manifest(db):
    return next(events(db, "start"))["data"]


class Journal:
    def __init__(self, directory):
        self.root = Path(directory)
        self.root.mkdir(exist_ok=True, parents=True, mode=0o700)
        self.lock = (self.root / ".lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise RuntimeError("run already active") from None
        self.db = sqlite3.connect(self.root / "journal.sqlite")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, kind TEXT, payload TEXT);
            CREATE TABLE IF NOT EXISTS snapshots(id INTEGER PRIMARY KEY, body BLOB);
            CREATE TABLE IF NOT EXISTS artifacts(hash TEXT PRIMARY KEY, source TEXT);
            CREATE TABLE IF NOT EXISTS meter(id INTEGER PRIMARY KEY, body TEXT);
        """)
        self.clock = time.monotonic()
        saved = self.db.execute("SELECT body FROM meter").fetchone()
        self.meter = (
            json.loads(saved[0])
            if saved
            else dict(calls=0, models=0, tokens=0, dollars=0.0, gpu_s=0.0, wall_s=0.0)
        )
        self.prior = self.meter["wall_s"]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()
        self.lock.close()

    def usage(self):
        self.meter["wall_s"] = self.prior + time.monotonic() - self.clock
        return self.meter.copy()

    def record(self, kind, data, state=None, artifact=None):
        with self.db:
            i = self.db.execute(
                "INSERT INTO events(kind,payload) VALUES(?,?)", (kind, encode(data))
            ).lastrowid
            if artifact is not None:
                self.db.execute("INSERT OR IGNORE INTO artifacts VALUES(?,?)", artifact)
            if state is not None:
                state["checkpoint"] = i
                self.db.execute(
                    "INSERT INTO snapshots VALUES(?,?)",
                    (i, zlib.compress(encode(state).encode(), 1)),
                )
            self.db.execute("REPLACE INTO meter VALUES(1,?)", (encode(self.usage()),))
        return i

    def get(self, i):
        return json.loads(
            self.db.execute("SELECT payload FROM events WHERE id=?", (i,)).fetchone()[0]
        )

    def source(self, uid):
        return self.db.execute("SELECT source FROM artifacts WHERE hash=?", (uid,)).fetchone()[0]
