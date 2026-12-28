"""Durable, bounded ingestion queue. One worker owns each SQLite file."""
from contextlib import closing, contextmanager
from hashlib import sha256
import json
import logging
from pathlib import Path
import sqlite3
from threading import Event, Thread
from uuid import uuid4

from filelock import FileLock

log = logging.getLogger("uvicorn.error")


class QueueFull(Exception):
    pass


class Jobs:
    def __init__(self, path: Path, ingest, capacity=32):
        self.path = path
        self.ingest = ingest
        self.capacity = capacity
        self.stop = Event()
        self.wake = Event()
        self.worker = Thread(target=self._run, name="ingestion", daemon=True)

    @contextmanager
    def _db(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA secure_delete=ON")
            yield db

    @contextmanager
    def running(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with FileLock(str(self.path) + ".lock", timeout=0, thread_local=False):
            with self._db() as db:
                db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, fingerprint TEXT, state TEXT NOT NULL,
                    name TEXT, body TEXT, chunks INTEGER, error TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP, finished_at TEXT
                )""")
                # A previous process may have exited after the Neo4j commit.
                # Replaying uses deterministic chunk IDs and MERGE writes.
                db.execute("UPDATE jobs SET state='queued' WHERE state='running'")
            self.worker.start()
            try:
                yield self
            finally:
                self.stop.set()
                self.wake.set()
                self.worker.join()

    def ready(self):
        with self._db() as db:
            db.execute("SELECT id FROM jobs LIMIT 1")
        return self.worker.is_alive() and not self.stop.is_set()

    def submit(self, name: str, body: str) -> str:
        fingerprint = sha256(json.dumps([name, body]).encode()).hexdigest()
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM jobs WHERE finished_at < datetime('now', '-7 days')")
            pending = db.execute("SELECT id, fingerprint FROM jobs WHERE finished_at IS NULL").fetchall()
            for row in pending:
                if row["fingerprint"] == fingerprint:
                    return row["id"]
            if len(pending) >= self.capacity:
                raise QueueFull
            job_id = uuid4().hex
            db.execute("INSERT INTO jobs(id,fingerprint,state,name,body) VALUES (?,?,'queued',?,?)",
                       (job_id, fingerprint, name, body))
        self.wake.set()
        return job_id

    def status(self, job_id):
        with self._db() as db:
            row = db.execute("""SELECT id,state,chunks,error,created_at,finished_at
                                FROM jobs WHERE id=?""", (job_id,)).fetchone()
        return dict(row) if row else None

    def _run(self):
        while not self.stop.is_set():
            self.wake.clear()
            with self._db() as db:
                row = db.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY rowid LIMIT 1").fetchone()
                if row:
                    db.execute("UPDATE jobs SET state='running' WHERE id=?", (row["id"],))
            if not row:
                self.wake.wait(5)
                continue
            job_id = row["id"]
            try:
                count = self.ingest(row["name"], row["body"])
                state, error = "succeeded", None
            except Exception as exc:
                count, state, error = None, "failed", "ingestion_failed"
                log.error("job=%s failure=%s", job_id, type(exc).__name__)
            with self._db() as db:
                db.execute("""UPDATE jobs SET state=?, chunks=?, error=?, finished_at=CURRENT_TIMESTAMP,
                              name=NULL, body=NULL, fingerprint=NULL WHERE id=?""",
                           (state, count, error, job_id))
            log.info("job=%s state=%s", job_id, state)
