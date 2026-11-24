import asyncio
import json
import sqlite3
from datetime import timedelta
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from mixhound.api.trace_viewer import build_trace_viewer
from mixhound.infrastructure import trace_export
from mixhound.infrastructure.storage import trace as storage
from mixhound.infrastructure.storage.trace import TraceArchive, connect, database_path
from mixhound.infrastructure.storage.trace_reader import TraceReader
from mixhound.infrastructure.trace_export import TraceExporter
from mixhound.main import create_trace_viewer
from mixhound.models.domain import DiscoveryRun, DiscoveryRunInput, now_utc
from mixhound.services.run_trace import TraceEvent, observe, operation, trace_scope
from mixhound.trace_cli import trace_cli


@pytest.fixture
def archived(tmp_path: Path) -> tuple[TraceReader, UUID, UUID]:
    run_id = uuid4()
    other = uuid4()

    async def write() -> None:
        path = database_path(tmp_path)
        async with TraceArchive(path, ("fixture-secret",), 90).open() as archive:
            assert archive is not None
            run = archive.new(str(run_id))
            with trace_scope(run):
                observe("run.queued", model="test", release="abcd")
                observe("run.running", status="running")
                with operation("stage", name="research"), operation("agent", label="research"):
                    observe("model.prompt", text="<script>alert(1)</script> fixture-secret")
                for index in range(50):
                    observe("test.event", index=index)
                observe("run.finished", status="completed", lost=run.lost)
            pending = archive.new(str(other))
            pending.record("run.queued", {"model": "other"})
        async with TraceArchive(path, (), 90).open() as archive:
            assert archive is not None

    asyncio.run(write())
    return TraceReader(tmp_path), run_id, other


def test_writer_and_reader_roundtrip(archived: tuple[TraceReader, UUID, UUID]) -> None:
    reader, run_id, other = archived
    run = reader.run(run_id)
    assert run is not None
    assert run["status"] == "completed"
    assert not run["incomplete"]
    interrupted = reader.run(other)
    assert interrupted is not None
    assert interrupted["incomplete"]
    assert interrupted["status"] == "interrupted"
    assert len(reader.runs()) == 2
    events = list(reader.events(run_id))
    assert events[-1]["kind"] == "run.finished"
    assert [item["seq"] for item in events] == list(range(1, len(events) + 1))
    assert events[3]["parent"] == events[2]["operation"]
    assert events[4]["redacted"]
    assert "fixture-secret" not in str(events)
    assert "[redacted]" in str(events[4])
    assert list(reader.events(run_id, after=int(str(events[-1]["seq"])))) == []


def test_viewer_authenticates_filters_and_escapes(archived: tuple[TraceReader, UUID, UUID]) -> None:
    reader, run_id, other = archived
    viewer = TestClient(build_trace_viewer(reader, "viewer-password"))
    auth = ("mixhound", "viewer-password")
    assert viewer.get("/").status_code == 401
    assert viewer.get("/", auth=("mixhound", "wrong")).status_code == 401
    assert str(run_id) in viewer.get("/?q=completed", auth=auth).text
    assert str(other) not in viewer.get("/?q=completed", auth=auth).text
    assert viewer.get(f"/runs/{uuid4()}", auth=auth).status_code == 404
    page = viewer.get(f"/runs/{run_id}", auth=auth)
    assert page.headers["cache-control"] == "no-store"
    assert "Next 50 events" in page.text
    assert "&lt;script&gt;" in page.text
    assert "<script>" not in page.text
    assert "model.prompt" in viewer.get(f"/runs/{run_id}?q=alert", auth=auth).text


def test_cli_exports_compares_and_pins(
    archived: tuple[TraceReader, UUID, UUID],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reader, run_id, other = archived
    monkeypatch.setenv("MIXHOUND_DATA_DIR", str(reader.root))
    assert trace_cli(["list", "--status", "completed", "--model", "test"]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == str(run_id)
    assert trace_cli(["list", "--since", "9999"]) == 0
    assert not capsys.readouterr().out
    assert trace_cli(["show", str(run_id), "--match", "model.prompt"]) == 0
    assert "## 5 · model.prompt" in capsys.readouterr().out
    assert trace_cli(["export", str(run_id)]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[0]["schema_version"] == 1
    assert lines[1:] == list(reader.events(run_id))
    assert trace_cli(["compare", str(run_id), str(other)]) == 0
    comparison = json.loads(capsys.readouterr().out)
    assert comparison["before"]["run"]["id"] == str(run_id)
    assert comparison["after"]["run"]["id"] == str(other)
    assert comparison["event_count_delta"]["model.prompt"] == -1
    assert trace_cli(["compare", str(run_id), str(uuid4())]) == 1
    assert trace_cli(["show", str(uuid4())]) == 1
    assert trace_cli(["pin", str(uuid4())]) == 1
    assert trace_cli(["pin", str(run_id)]) == 0
    assert trace_cli(["unpin", str(run_id)]) == 0


async def test_retention_preserves_only_pinned_expired_runs(
    archived: tuple[TraceReader, UUID, UUID],
) -> None:
    reader, run_id, other = archived
    assert reader.pin(run_id, value=True)
    with connect(reader.path, write=True) as db:
        db.execute("UPDATE runs SET finished=?", ((now_utc() - timedelta(days=91)).isoformat(),))

    async with TraceArchive(reader.path, (), 90).open() as archive:
        assert archive is not None
    assert reader.run(run_id) is not None
    assert reader.run(other) is None


async def test_archive_fails_open_on_disk_errors_and_marks_gaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = database_path(tmp_path)
    blocked = tmp_path / "blocked"
    blocked.touch()
    async with TraceArchive(blocked / "archive", (), 90).open() as archive:
        assert archive is None
    monkeypatch.setattr(storage, "MAX_RUN_BYTES", 800)
    writer = TraceArchive(path, (), 90)
    original = writer._write

    def fail_once(event: TraceEvent) -> None:
        if event.kind == "error":
            raise sqlite3.OperationalError("disk is full")
        original(event)

    monkeypatch.setattr(writer, "_write", fail_once)
    run_id = uuid4()
    async with writer.open() as archive:
        assert archive is not None
        run = archive.new(str(run_id))
        run.record("run.queued", {"model": "test"})
        run.record("error", {})
        run.record("model.start", {"large": uuid4().hex * 100_000})
        run.record("run.finished", {"status": "completed", "lost": 1})
    reader = TraceReader(tmp_path)
    run_record = reader.run(run_id)
    assert run_record is not None
    assert run_record["incomplete"] == 1
    assert [event["seq"] for event in reader.events(run_id)] == [1, 4]


async def test_root_and_child_spans_exclude_contents() -> None:
    posts: list[dict[str, list[dict[str, list[dict[str, list[dict[str, object]]]]]]]] = []

    def send(request: httpx.Request) -> httpx.Response:
        posts.append(json.loads(request.content))
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
        exporter = TraceExporter("http://collector/v1/traces", client)
        async with exporter.open():
            run = TraceArchive(Path(), (), 90, exporter.observe).new(str(uuid4()))

            def submit(event: TraceEvent) -> bool:
                exporter.observe(event)
                return True

            run.submit = submit
            with trace_scope(run):
                observe("run.queued", input="private payload")
                with (
                    pytest.raises(ValueError, match="internal error"),
                    operation("stage", name="test"),
                ):
                    raise ValueError("internal error")
                observe("run.finished", status="failed", failure_code="invalid_result")
    spans = [
        span
        for post in posts
        for resource in post["resourceSpans"]
        for scope in resource["scopeSpans"]
        for span in scope["spans"]
    ]
    assert len(spans) == 2
    assert spans[0]["parentSpanId"] == spans[1]["spanId"]
    assert spans[0]["status"] == {"code": 2}
    assert "private payload" not in str(posts)
    assert "internal error" not in str(posts)


@pytest.mark.parametrize("run_directory", ["store/runs", "runs"])
def test_legacy_and_unavailable_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_directory: str
) -> None:

    monkeypatch.setenv("MIXHOUND_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("MIXHOUND_OBSERVABILITY__VIEWER_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    reader = TraceReader(tmp_path)
    assert list(reader.events(uuid4())) == []
    assert not reader.pin(uuid4(), value=True)
    with pytest.raises(ValueError, match="VIEWER_TOKEN"):
        create_trace_viewer()
    monkeypatch.setenv("MIXHOUND_OBSERVABILITY__VIEWER_TOKEN", "password")
    client = TestClient(create_trace_viewer())
    auth = ("mixhound", "password")
    run = DiscoveryRun(session_id=uuid4(), input=DiscoveryRunInput(), status="failed")
    folder = tmp_path / run_directory
    folder.mkdir(parents=True)
    (folder / f"{run.id}.json").write_text(run.model_dump_json())
    (folder / "corrupted.json").write_text("{")
    record = reader.run(run.id)
    assert record is not None
    assert record["archive"] == "unavailable"
    assert record["status"] == "failed"
    assert reader.runs() == [record]
    assert f'<option value="{run.id}">' in client.get("/", auth=auth).text
    assert client.get(f"/runs/{run.id}", auth=auth).status_code == 200

    reader.path.parent.mkdir()
    reader.path.write_text("invalid sqlite")
    assert client.get("/", auth=auth).status_code == 503
    assert client.get(f"/runs/{run.id}", auth=auth).status_code == 503
    assert trace_cli(["list"]) == 1


async def test_recorder_tracks_queue_gaps_and_cancellation(tmp_path: Path) -> None:
    writer = TraceArchive(database_path(tmp_path), (), 90)
    writer.queue = asyncio.Queue(maxsize=2)
    trace = writer.new(str(uuid4()))
    with trace_scope(trace):
        trace.record("unsupported", {"value": object()})
        with pytest.raises(asyncio.CancelledError), operation("stage", name="cancel"):
            raise asyncio.CancelledError()
        observe("overflow")
    assert trace.seq == 4
    assert trace.lost == 2
    start = writer.queue.get_nowait()
    end = writer.queue.get_nowait()
    assert start is not None
    assert end is not None
    assert start.operation == end.operation
    assert end.data["status"] == "cancelled"


async def test_exporter_failure_and_capacity(monkeypatch: pytest.MonkeyPatch) -> None:

    def fail(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    monkeypatch.setattr(trace_export, "_BATCH_SIZE", 1)
    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
        exporter = TraceExporter("https://collector/v1/traces", client)
        exporter.queue = asyncio.Queue(maxsize=1)
        archive = TraceArchive(Path(), (), 90, exporter.observe)

        def submit(event: TraceEvent) -> bool:
            exporter.observe(event)
            return True

        run = archive.new(str(uuid4()))
        run.submit = submit
        with trace_scope(run):
            observe("run.queued", input={"authorization": "credential"})
            with operation("stage"):
                observe("intermediate")
            with operation("stage"):
                observe("other")
            observe("run.finished", status="completed")
        assert exporter.dropped == 2
        async with exporter.open():
            pass


async def test_debug_candidates_keeps_dropped_tracks_and_trace_gaps(tmp_path: Path) -> None:
    run_id, candidate_id = uuid4(), uuid4()
    async with TraceArchive(database_path(tmp_path), (), 90).open() as archive:
        assert archive is not None
        trace = archive.new(str(run_id))
        with trace_scope(trace):
            observe("run.queued", model="test", release="revision")
            observe(
                "candidate.initial",
                result={
                    "results": [{"id": candidate_id, "artist": "Artist", "title": "Track"}],
                    "unverified_leads": [],
                },
            )
            observe("stage.start", name="evidence")
            observe(
                "candidate.screen",
                candidate=candidate_id,
                action="dropped",
                reason="Outside year range",
            )
            observe("run.finished", status="completed", lost=1)
    reader = TraceReader(tmp_path)
    debug = reader.debug_candidates(run_id)
    assert debug.trace_status == "incomplete"
    assert debug.release == "revision"
    (candidate,) = debug.candidates
    assert candidate.id == candidate_id
    assert candidate.disposition == "dropped"
    assert candidate.stage == "evidence"
    assert candidate.reason == "Outside year range"
    assert reader.debug_candidates(uuid4()).trace_status == "unavailable"
