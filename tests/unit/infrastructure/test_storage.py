import json
import os
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import pytest

from mixhound.infrastructure.storage.files import (
    FileDiagnostics,
    FileResearchContexts,
    FileRuns,
    FileSessions,
    FileStore,
    StoredDataError,
)
from mixhound.infrastructure.storage.memory import MemoryDiagnostics, MemoryRuns, MemorySessions
from mixhound.infrastructure.storage.records import RunInputChangedError
from mixhound.memory.repository import RunRepository, SessionRepository
from mixhound.models.domain import (
    DiscoveryRun,
    DiscoveryRunInput,
    DiscoverySession,
    DiscoverySettings,
    DiscoveryTrack,
    ResearchContext,
    RunMetrics,
)

type Factory[T] = Callable[[Path], T]

SESSIONS: list[Factory[SessionRepository]] = [
    lambda _: MemorySessions(),
    lambda root: FileSessions(FileStore(root)),
]
RUNS: list[Factory[RunRepository]] = [
    lambda _: MemoryRuns(),
    lambda root: FileRuns(FileStore(root)),
]


async def test_file_investigations_survive_reopening(tmp_path: Path) -> None:
    first = ResearchContext(title="First")
    second = ResearchContext(title="Second")
    repository = FileResearchContexts(FileStore(tmp_path))
    await repository.save(second)
    await repository.save(first)

    reopened = FileResearchContexts(FileStore(tmp_path))
    assert await reopened.get(first.id) == first
    assert await reopened.get(uuid4()) is None
    assert await reopened.list() == [first, second]


def test_old_session_loads_without_investigation() -> None:
    session = DiscoverySession.model_validate_json('{"name": "Before investigations"}')
    assert session.research_context_id is None
    context_id = uuid4()
    old_session = DiscoverySession.model_validate_json(
        json.dumps({"name": "Linked", "investigation_id": str(context_id)})
    )
    assert old_session.research_context_id == context_id
    assert old_session.model_dump(by_alias=True)["investigation_id"] == context_id
    old_run = DiscoveryRun.model_validate_json(
        json.dumps({"session_id": str(session.id), "input": {"settings": {"depth": "deep"}}})
    )
    assert old_run.investigation_id == session.id
    assert old_run.input.settings.depth == "deep"
    assert old_run.input.settings.repeat_scope == "project"
    assert old_run.input.repeat_investigation_ids == ()


@pytest.mark.parametrize("factory", SESSIONS, ids=["memory", "files"])
async def test_sessions_keep_order_settings_and_updates(
    factory: Factory[SessionRepository], tmp_path: Path
) -> None:
    repository = factory(tmp_path)
    first, second = DiscoverySession(name="one"), DiscoverySession(name="two")

    assert await repository.list() == []
    assert await repository.default_settings() == DiscoverySettings()
    await repository.save(first)
    await repository.save(second)
    first.name = "renamed"
    await repository.save(first)
    await repository.save_default_settings(DiscoverySettings(depth="deep"))

    assert [item.name for item in await repository.list()] == ["renamed", "two"]
    assert await repository.get(second.id) == second
    assert await repository.get(uuid4()) is None
    assert (await repository.default_settings()).depth == "deep"


@pytest.mark.parametrize("factory", SESSIONS, ids=["memory", "files"])
async def test_session_update_commits_only_on_success(
    factory: Factory[SessionRepository], tmp_path: Path
) -> None:
    repository = factory(tmp_path)
    session = DiscoverySession.model_validate({"name": "Original", "investigation_id": uuid4()})

    def rename(current: DiscoverySession) -> None:
        current.name = "Renamed"

    def fail(current: DiscoverySession) -> None:
        current.name = "Invalid"
        raise ValueError("invalid change")

    assert await repository.update(session.id, rename) is None
    await repository.save(session)
    with pytest.raises(ValueError, match="invalid change"):
        await repository.update(session.id, fail)
    assert await repository.get(session.id) == session

    updated = await repository.update(session.id, rename)
    assert updated is not None
    assert updated.name == "Renamed"
    assert updated.updated_at > session.updated_at
    assert updated.research_context_id == session.research_context_id
    updated.name = "Local change"
    [stored] = await repository.list()
    assert stored.name == "Renamed"


@pytest.mark.parametrize("factory", RUNS, ids=["memory", "files"])
async def test_runs_keep_their_input_and_list_unfinished_ones(
    factory: Factory[RunRepository], tmp_path: Path
) -> None:
    repository = factory(tmp_path)
    session = uuid4()
    queued = DiscoveryRun(session_id=session, input=DiscoveryRunInput())
    done = DiscoveryRun(session_id=session, input=DiscoveryRunInput(), status="completed")

    await repository.save(queued)
    await repository.save(done)
    queued.status = "running"
    await repository.save(queued)

    assert await repository.get(queued.id) == queued
    assert await repository.get(uuid4()) is None
    assert [run.id for run in await repository.unfinished()] == [queued.id]
    queued.input = DiscoveryRunInput(message="changed")
    with pytest.raises(RunInputChangedError, match="immutable"):
        await repository.save(queued)


async def test_memory_repositories_return_copies() -> None:
    sessions = MemorySessions()
    session = DiscoverySession(name="one")
    await sessions.save(session)

    (await sessions.list())[0].name = "changed"

    assert (await sessions.get(session.id)) == session


async def test_files_are_private_and_survive_a_new_store(tmp_path: Path) -> None:
    session = DiscoverySession(name="kept")
    await FileSessions(FileStore(tmp_path)).save(session)

    assert await FileSessions(FileStore(tmp_path)).get(session.id) == session
    assert (tmp_path / "sessions" / f"{session.id}.json").stat().st_mode & 0o777 == 0o600
    assert list(tmp_path.rglob("*.tmp")) == []


async def test_unreadable_files_are_reported(tmp_path: Path) -> None:
    run = DiscoveryRun(session_id=uuid4(), input=DiscoveryRunInput())
    runs = FileRuns(FileStore(tmp_path))
    await runs.save(run)
    (tmp_path / "runs" / f"{run.id}.json").write_text("{")

    with pytest.raises(StoredDataError, match="Unreadable"):
        await runs.get(run.id)


async def test_a_session_file_missing_from_disk_is_skipped(tmp_path: Path) -> None:
    sessions = FileSessions(FileStore(tmp_path))
    session = DiscoverySession(name="gone")
    await sessions.save(session)
    (tmp_path / "sessions" / f"{session.id}.json").unlink()

    assert await sessions.list() == []


async def test_diagnostics_are_written_and_old_ones_pruned(tmp_path: Path) -> None:
    now = [100 * 86_400.0]
    diagnostics = FileDiagnostics(FileStore(tmp_path), clock=lambda: now[0])
    old, new = uuid4(), uuid4()

    await diagnostics.write(old, {"run": "old"})
    os.utime(tmp_path / "diagnostics" / f"{old}.json", (0, 0))
    await diagnostics.write(new, {"run": "new", "id": new})

    assert [path.stem for path in (tmp_path / "diagnostics").glob("*.json")] == [str(new)]

    memory = MemoryDiagnostics()
    await memory.write(new, {"a": 1})
    assert memory.payloads == {new: {"a": 1}}


async def test_legacy_settings_load_from_index_session_and_run_files(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    sessions, runs = FileSessions(store), FileRuns(store)
    settings = {"mode": "pipeline", "parallel_strategies": True, "minutes": 7}
    session = DiscoverySession(name="Legacy")
    run = DiscoveryRun(
        session_id=session.id,
        input=DiscoveryRunInput(instructions="More"),
        metrics=RunMetrics(stages={"profile": 1.0}, verified=1),
        results=[DiscoveryTrack(artist="Low", title="Words")],
    )
    index = {"session_ids": [str(session.id)], "settings": settings}
    store.write(tmp_path / "index.json", json.dumps(index))
    session_data = session.model_dump(mode="json") | {
        "settings": settings,
        "run_ids": [str(run.id)],
    }
    store.write(tmp_path / "sessions" / f"{session.id}.json", json.dumps(session_data))
    run_data = run.model_dump(mode="json")
    run_data["input"]["settings"] = settings
    run_path = tmp_path / "runs" / f"{run.id}.json"
    store.write(run_path, json.dumps(run_data))

    assert await sessions.default_settings() == DiscoverySettings(minutes=7)
    [loaded_session] = await sessions.list()
    assert loaded_session.settings.minutes == 7
    assert loaded_session.run_ids == [run.id]
    [loaded_run] = await runs.unfinished()
    assert loaded_run.input.settings.minutes == 7
    assert loaded_run.results == run.results
    assert loaded_run.metrics == run.metrics

    loaded_run.status = "failed"
    await runs.save(loaded_run)
    assert await runs.get(run.id) == loaded_run
