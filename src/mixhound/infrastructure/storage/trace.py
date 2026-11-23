import asyncio
import json
import logging
import sqlite3
import zlib
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, closing, contextmanager
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import cast
from uuid import uuid4

from mixhound.infrastructure.redaction import redact_payload
from mixhound.models.domain import now_utc
from mixhound.services.run_trace import RunTrace, TraceEvent

log = logging.getLogger(__name__)
MAX_RUN_BYTES = 128 * 1024 * 1024

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, trace_id TEXT NOT NULL, started TEXT NOT NULL,
    finished TEXT, status TEXT NOT NULL DEFAULT 'queued',
    incomplete INTEGER NOT NULL DEFAULT 0, pinned INTEGER NOT NULL DEFAULT 0,
    bytes INTEGER NOT NULL DEFAULT 0, model TEXT, release TEXT
);
CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL, body BLOB NOT NULL, PRIMARY KEY (run_id, seq)
);
CREATE TABLE IF NOT EXISTS operations (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    id TEXT NOT NULL, parent TEXT, seq INTEGER NOT NULL, label TEXT NOT NULL,
    PRIMARY KEY (run_id, id)
);
"""


def database_path(root: Path) -> Path:
    """Locate the archive independently of the discovery repositories."""
    return root / "observability" / "runs.sqlite3"


@contextmanager
def connect(path: Path, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    """Open a short archive transaction in the requested access mode."""
    mode = "rw" if write else "ro"
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode={mode}", uri=True)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        yield db


class TraceArchive:
    """Persist run observations through a bounded, single-writer queue."""

    def __init__(
        self,
        path: Path,
        secrets: tuple[str, ...],
        days: int,
        export: Callable[[TraceEvent], None] | None = None,
    ) -> None:
        self.path = path
        self.secrets = tuple(sorted(set(filter(None, secrets)), key=len, reverse=True))
        self.days = days
        self.export = export
        self.queue: asyncio.Queue[TraceEvent | None] = asyncio.Queue(maxsize=256)
        self.failed: set[str] = set()

    def new(self, run_id: str) -> RunTrace:
        """Create a recorder for one run."""
        return RunTrace(run_id, self.submit, uuid4().hex)

    def submit(self, event: TraceEvent) -> bool:
        """Enqueue an event without making discovery wait on disk."""
        # Reserve space for terminal records from the active run and the queued runs.
        if (
            event.kind not in {"run.output", "run.finished"}
            and self.queue.qsize() >= self.queue.maxsize - self.queue.maxsize // 4
        ):
            return False
        try:
            self.queue.put_nowait(event)
        except asyncio.QueueFull:
            return False
        return True

    def _initialize(self) -> None:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path.touch(mode=0o600, exist_ok=True)
        with connect(self.path, write=True) as db:
            db.executescript(_SCHEMA)
            db.execute(
                "UPDATE runs SET status='interrupted', incomplete=1, finished=? "
                "WHERE finished IS NULL",
                (now_utc().isoformat(),),
            )
            self._prune(db)

    def _prune(self, db: sqlite3.Connection) -> None:
        cutoff = (now_utc() - timedelta(days=self.days)).isoformat()
        db.execute("DELETE FROM runs WHERE pinned=0 AND finished < ?", (cutoff,))

    def _write(self, event: TraceEvent) -> TraceEvent:
        cleaned = replace(
            event, data=cast(dict[str, object], redact_payload(event.data, self.secrets))
        )
        body = zlib.compress(
            json.dumps({"event": vars(cleaned), "redacted": cleaned.data != event.data}).encode(),
            level=3,
        )
        with connect(self.path, write=True) as db:
            db.execute(
                "INSERT OR IGNORE INTO runs(id,trace_id,started) VALUES (?,?,?)",
                (event.run_id, event.trace_id, event.timestamp),
            )
            if event.kind == "run.queued":
                db.execute(
                    "UPDATE runs SET model=?, release=? WHERE id=?",
                    (
                        redact_payload(event.data.get("model"), self.secrets),
                        redact_payload(event.data.get("release"), self.secrets),
                        event.run_id,
                    ),
                )
            if event.kind in {"run.running", "run.finished"}:
                terminal = event.kind == "run.finished"
                db.execute(
                    "UPDATE runs SET status=?, finished=?, incomplete=max(incomplete,?) WHERE id=?",
                    (
                        event.data.get("status"),
                        event.timestamp if terminal else None,
                        int(bool(event.data.get("lost")) or event.run_id in self.failed),
                        event.run_id,
                    ),
                )
            size = db.execute("SELECT bytes FROM runs WHERE id=?", (event.run_id,)).fetchone()[0]
            if size + len(body) <= MAX_RUN_BYTES or event.kind == "run.finished":
                db.execute("INSERT INTO events VALUES (?,?,?)", (event.run_id, event.seq, body))
                db.execute("UPDATE runs SET bytes=bytes+? WHERE id=?", (len(body), event.run_id))
                if event.operation and event.kind.endswith(".start"):
                    self._index_operation(db, event)
            else:
                db.execute("UPDATE runs SET incomplete=1 WHERE id=?", (event.run_id,))
            if event.kind == "run.finished":
                self._prune(db)
        return cleaned

    def _index_operation(self, db: sqlite3.Connection, event: TraceEvent) -> None:
        label = event.data.get("name") or event.data.get("label") or event.data.get("tool")
        name = f"{event.kind.removesuffix('.start')} · {label}" if label else event.kind
        db.execute(
            "INSERT OR IGNORE INTO operations VALUES (?,?,?,?,?)",
            (
                event.run_id,
                event.operation,
                event.parent,
                event.seq,
                redact_payload(name, self.secrets),
            ),
        )

    async def _drain(self) -> None:
        while (event := await self.queue.get()) is not None:
            try:
                cleaned = await asyncio.to_thread(self._write, event)
            except OSError, sqlite3.Error, ValueError:
                self.failed.add(event.run_id)
                log.warning("run_trace_write_failed run_id=%s seq=%d", event.run_id, event.seq)
            else:
                if self.export is not None:
                    try:
                        self.export(cleaned)
                    except TypeError, ValueError, OverflowError:
                        log.warning("run_trace_export_mapping_failed seq=%d", event.seq)
            finally:
                if event.kind == "run.finished":
                    self.failed.discard(event.run_id)

    @asynccontextmanager
    async def open(self) -> AsyncIterator[TraceArchive | None]:
        """Start and drain the writer within the application lifespan."""
        try:
            await asyncio.to_thread(self._initialize)
        except OSError, sqlite3.Error:
            log.warning("run_trace_archive_unavailable")
            yield None
            return
        worker = asyncio.create_task(self._drain())
        try:
            yield self
        finally:
            await self.queue.put(None)
            await worker
