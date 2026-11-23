import json
import sqlite3
import zlib
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID

from mixhound.infrastructure.storage.trace import connect, database_path


class TraceReader:
    """Read archived events and fall back to historical run records."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = database_path(root)
        self._run_folders = (root / "store" / "runs", root / "runs")

    def runs(self) -> list[dict[str, object]]:
        """Read the archive index and include older runs."""
        indexed: dict[str, dict[str, object]] = {}
        if self.path.is_file():
            with connect(self.path) as db:
                indexed = {row["id"]: dict(row) for row in db.execute("SELECT * FROM runs")}
        for folder in self._run_folders:
            for file in folder.glob("*.json"):
                if file.stem not in indexed and (old := self._legacy(file)):
                    indexed[file.stem] = old
        return sorted(indexed.values(), key=lambda item: str(item["started"]), reverse=True)

    def run(self, run_id: UUID) -> dict[str, object] | None:
        """Read the index row for one run."""
        if self.path.is_file():
            with connect(self.path) as db:
                row = db.execute("SELECT * FROM runs WHERE id=?", (str(run_id),)).fetchone()
                if row is not None:
                    return dict(row)
        for folder in self._run_folders:
            if (old := self._legacy(folder / f"{run_id}.json")) is not None:
                return old
        return None

    def _legacy(self, file: Path) -> dict[str, object] | None:
        try:
            run = json.loads(file.read_text())
        except OSError, ValueError:
            return None
        return {
            "id": file.stem,
            "started": run["created_at"],
            "finished": run["finished_at"],
            "status": run["status"],
            "model": run["input"]["settings"]["model"],
            "incomplete": 1,
            "archive": "unavailable",
            "result_count": len(run["results"]),
            "failure_code": run["failure_code"],
            "metrics": run["metrics"],
        }

    def events(self, run_id: UUID, *, after: int = 0) -> Iterator[dict[str, object]]:
        """Yield events in order without holding a read transaction during rendering."""
        if not self.path.is_file():
            return
        while True:
            with connect(self.path) as db:
                rows = db.execute(
                    "SELECT seq, body FROM events WHERE run_id=? AND seq>? ORDER BY seq LIMIT 32",
                    (str(run_id), after),
                ).fetchall()
            if not rows:
                return
            for row in rows:
                payload = json.loads(zlib.decompress(row["body"]))
                yield {**payload["event"], "redacted": payload["redacted"]}
            after = rows[-1]["seq"]

    def operations(self, run_id: UUID) -> list[dict[str, object]]:
        """Return the compact operation tree index for a run."""
        if not self.path.is_file():
            return []
        with connect(self.path) as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT id, parent, label FROM operations WHERE run_id=? ORDER BY seq",
                    (str(run_id),),
                )
            ]

    def pin(self, run_id: UUID, value: bool) -> bool:
        """Set whether retention applies to an archived run."""
        if not self.path.is_file():
            return False
        with connect(self.path, write=True) as db:
            return bool(
                db.execute(
                    "UPDATE runs SET pinned=? WHERE id=?", (int(value), str(run_id))
                ).rowcount
            )


def archive_error(error: sqlite3.Error) -> str:
    """Describe an archive error without exposing local paths or payloads."""
    return f"Archive temporarily unavailable ({type(error).__name__})"
