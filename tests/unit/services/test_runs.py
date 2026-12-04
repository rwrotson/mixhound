import asyncio
from collections.abc import Callable
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from mixhound.infrastructure.queue import AsyncioRunQueue, QueueRejectedError
from mixhound.infrastructure.storage.files import FileSessions, FileStore
from mixhound.infrastructure.storage.memory import MemoryRuns
from mixhound.memory.context import RunHistory
from mixhound.models.domain import (
    DiscoveryReference,
    DiscoveryRun,
    DiscoveryRunInput,
    DiscoverySettings,
    DiscoveryTrack,
    FeedbackEvent,
    Investigation,
    RepeatScope,
)
from mixhound.models.state import RunProgress, RunStatusEvent
from mixhound.services.context import exclusions_from_history
from mixhound.services.evidence.screening import exclusion_reason
from mixhound.services.ports import Job
from mixhound.services.run_state import RunState
from mixhound.services.run_trace import RunTrace, TraceEvent
from mixhound.services.runs import (
    InvalidResearchInputError,
    RunNotActiveError,
    RunRejectedError,
)
from mixhound.services.sessions import RunNotFoundError, SessionNotFoundError
from tests.support.runs import FakeExecutor, Harness, positive


class FlakyRuns(MemoryRuns):
    def __init__(self) -> None:
        super().__init__()
        self.fail_save = False
        self.fail_get = False
        self.on_get: Callable[[UUID], None] | None = None

    async def get(self, run_id: UUID) -> DiscoveryRun | None:
        if self.fail_get:
            raise OSError("disk gone")
        if self.on_get is not None:
            self.on_get(run_id)
        return await super().get(run_id)

    async def save(self, run: DiscoveryRun) -> None:
        if self.fail_save:
            raise OSError("disk full")
        await super().save(run)


async def statuses(harness: Harness, run_id: UUID) -> list[str]:
    return [event.status for event in harness.events.history(run_id)]


async def stored(harness: Harness, run_id: UUID) -> DiscoveryRun:
    run = await harness.runs.get(run_id)
    assert run is not None
    return run


async def test_run_is_queued_executed_and_stored() -> None:
    harness = Harness()
    recorded: list[TraceEvent] = []

    def submit(event: TraceEvent) -> bool:
        recorded.append(event)
        return True

    harness.service.trace_factory = lambda run_id: RunTrace(run_id, submit, "trace")
    session = await harness.session()

    run = await harness.service.create(session.id, " Find more ", [positive()], DiscoverySettings())
    await harness.idle()

    assert run.status == "queued"
    assert run.input.instructions == "Find more"
    assert not run.input.refinement
    assert (await stored(harness, run.id)).status == "completed"
    assert (await harness.sessions.get(session.id)).run_ids == [run.id]  # type: ignore[union-attr]
    assert harness.events.history(run.id)[0] == RunStatusEvent(status="queued", position=1)
    assert await statuses(harness, run.id) == ["queued", "running", "completed"]
    assert harness.diagnostics.payloads[run.id] == {
        "run_id": str(run.id),
        "session_id": str(run.session_id),
    }
    assert harness.executor.calls == [(run.id, 0)]
    assert run.id not in harness.service.active
    assert [item.kind for item in recorded] == [
        "run.queued",
        "run.running",
        "run.context",
        "stage.start",
        "stage.end",
        "run.output",
        "run.finished",
    ]
    assert recorded[-1].data == {
        "status": "completed",
        "failure_code": None,
        "stored": True,
        "lost": 0,
    }
    assert run.id not in harness.service.traces


async def test_run_attachment_preserves_a_concurrent_rename(tmp_path: Path) -> None:
    saving = asyncio.Event()
    renamed = asyncio.Event()

    class PausedRuns(MemoryRuns):
        async def save(self, run: DiscoveryRun) -> None:
            if run.status == "queued":
                saving.set()
                await renamed.wait()
            await super().save(run)

    harness = Harness(runs=PausedRuns())
    sessions = FileSessions(FileStore(tmp_path))
    harness.service.sessions = sessions
    harness.service.research_contexts = harness.research_contexts
    harness.session_service.sessions = FileSessions(FileStore(tmp_path))
    session = Investigation(name="Legacy")
    await sessions.save(session)

    async def rename() -> Investigation:
        await saving.wait()
        try:
            return await harness.session_service.rename(session.id, "Renamed during submission")
        finally:
            renamed.set()

    run, renamed_session = await asyncio.gather(
        harness.service.create(session.id, "More", [positive()], DiscoverySettings()), rename()
    )
    await harness.idle()

    current = await sessions.get(session.id)
    assert current is not None
    assert current.name == renamed_session.name == "Renamed during submission"
    assert current.run_ids == [run.id]
    assert current.research_context_id == session.id
    assert current.updated_at > renamed_session.updated_at


async def test_refinement_snapshots_feedback_and_drops_neutral_references() -> None:
    harness = Harness()
    liked = DiscoveryTrack(artist="Liked", title="One")
    unrated = DiscoveryTrack(artist="Unrated", title="Two")
    excluded = DiscoveryTrack(artist="Excluded", title="Three")
    session = await harness.session()
    earlier = DiscoveryRun(
        session_id=session.id,
        input=DiscoveryRunInput(),
        status="completed",
        results=[liked, unrated, excluded],
    )
    await harness.runs.save(earlier)
    session.run_ids = [earlier.id]
    session.feedback_events = [
        FeedbackEvent(
            run_id=earlier.id, track_id=liked.id, action="mark", weight=4, polarity="positive"
        ),
        FeedbackEvent(
            run_id=earlier.id, track_id=liked.id, action="comment", text="Keep the sparse drums"
        ),
        FeedbackEvent(
            run_id=earlier.id, track_id=unrated.id, action="mark", weight=3, polarity="negative"
        ),
        FeedbackEvent(
            run_id=earlier.id, track_id=unrated.id, action="comment", text="Omit after clearing"
        ),
        FeedbackEvent(run_id=earlier.id, track_id=unrated.id, action="mark", polarity="neutral"),
        FeedbackEvent(
            run_id=earlier.id, track_id=excluded.id, action="comment", text="Omit without a mark"
        ),
        FeedbackEvent(run_id=earlier.id, track_id=excluded.id, action="exclude"),
    ]
    await harness.sessions.save(session)
    off = DiscoveryReference(kind="manual", artist="Off", title="Two", polarity="neutral")

    reference = positive().model_copy(update={"note": "Match the bass tone"})
    run = await harness.service.create(session.id, "More", [reference, off], DiscoverySettings())
    await harness.idle()

    assert run.input.refinement
    assert [item.artist for item in run.input.references] == ["Artist"]
    assert run.input.references[0].note == "Match the bass tone"
    assert [item["artist"] for item in run.input.feedback] == ["Liked", "Excluded"]
    assert run.input.feedback[0]["reason"] == "Keep the sparse drums"
    assert run.input.feedback[1]["reason"] is None
    assert run.input.feedback[1]["excluded"] is True
    assert harness.executor.calls == [(run.id, 1)]


async def test_submission_reads_each_prior_run_once() -> None:
    allow_start = asyncio.Event()

    class GatedQueue(AsyncioRunQueue):
        async def submit(self, run_id: UUID, job: Job) -> int:
            async def gated_job() -> None:
                await allow_start.wait()
                await job()

            return await super().submit(run_id, gated_job)

    runs = FlakyRuns()
    harness = Harness(runs=runs, queue=GatedQueue())
    session = await harness.session()
    track = DiscoveryTrack(artist="Earlier", title="Result")
    first = DiscoveryRun(
        session_id=session.id, input=DiscoveryRunInput(), status="completed", results=[track]
    )
    second = DiscoveryRun(session_id=session.id, input=DiscoveryRunInput(), status="failed")
    await runs.save(first)
    await runs.save(second)
    missing = uuid4()
    session.run_ids = [first.id, missing, second.id, first.id]
    session.feedback_events = [FeedbackEvent(run_id=first.id, track_id=track.id, action="exclude")]
    await harness.sessions.save(session)
    reads: list[UUID] = []
    runs.on_get = reads.append

    try:
        run = await harness.service.create(session.id, "More", [positive()], DiscoverySettings())
        assert reads == [first.id, missing, second.id]
        assert [item["artist"] for item in run.input.feedback] == ["Earlier", "Earlier"]
    finally:
        allow_start.set()
        await harness.idle()


@pytest.mark.parametrize(
    ("instructions", "references"),
    [
        ("  ", [positive()]),
        ("More", []),
        ("More", [DiscoveryReference(kind="manual", artist="A", title="B", polarity="negative")]),
    ],
)
async def test_run_needs_instructions_and_a_positive_reference(
    instructions: str, references: list[DiscoveryReference]
) -> None:
    harness = Harness()
    session = await harness.session()

    with pytest.raises(InvalidResearchInputError, match="positive reference"):
        await harness.service.create(session.id, instructions, references, DiscoverySettings())

    assert harness.runs.runs == {}


async def test_unknown_session_is_not_found() -> None:
    with pytest.raises(SessionNotFoundError):
        await Harness().service.create(uuid4(), "More", [positive()], DiscoverySettings())


async def test_session_allows_one_active_run() -> None:
    harness = Harness(executor=FakeExecutor(gated=True))
    session = await harness.session()
    await harness.service.create(session.id, "More", [positive()], DiscoverySettings())

    with pytest.raises(RunRejectedError, match="active run"):
        await harness.service.create(session.id, "More", [positive()], DiscoverySettings())

    harness.executor.gate.set()
    await harness.idle()


async def test_full_queue_stores_nothing() -> None:
    harness = Harness(executor=FakeExecutor(gated=True), queue=AsyncioRunQueue(max_pending=1))
    first, second, third = [await harness.session() for _ in range(3)]
    await harness.service.create(first.id, "More", [positive()], DiscoverySettings())
    await harness.executor.started.wait()
    await harness.service.create(second.id, "More", [positive()], DiscoverySettings())

    with pytest.raises(QueueRejectedError, match="full"):
        await harness.service.create(third.id, "More", [positive()], DiscoverySettings())

    assert len(harness.runs.runs) == 2
    assert (await harness.sessions.get(third.id)).run_ids == []  # type: ignore[union-attr]
    harness.executor.gate.set()
    await harness.idle()


async def test_failed_store_withdraws_the_queued_job() -> None:
    harness = Harness(runs=FlakyRuns())
    session = await harness.session()
    harness.runs.fail_save = True  # type: ignore[attr-defined]

    with pytest.raises(OSError, match="disk full"):
        await harness.service.create(session.id, "More", [positive()], DiscoverySettings())

    assert harness.queue.queued() == []
    assert harness.executor.calls == []


async def test_other_process_owning_the_runs_rejects_new_ones() -> None:
    harness = Harness(owner=False)
    session = await harness.session()

    assert not harness.service.ready
    with pytest.raises(RunRejectedError, match="Another process"):
        await harness.service.create(session.id, "More", [positive()], DiscoverySettings())


async def test_cancel_queued_run() -> None:
    harness = Harness(executor=FakeExecutor(gated=True))
    first, second = await harness.session(), await harness.session()
    await harness.service.create(first.id, "More", [positive()], DiscoverySettings())
    await harness.executor.started.wait()
    queued = await harness.service.create(second.id, "More", [positive()], DiscoverySettings())

    cancelled = await harness.service.cancel(queued.id)

    assert cancelled.status == "cancelled"
    assert cancelled.finished_at is not None
    assert (await stored(harness, queued.id)).status == "cancelled"
    assert await statuses(harness, queued.id) == ["queued", "cancelled"]
    assert harness.queue.queued() == []
    harness.executor.gate.set()
    await harness.idle()
    assert [run_id for run_id, _ in harness.executor.calls] != [queued.id]


async def test_cancel_running_run() -> None:
    harness = Harness(executor=FakeExecutor(gated=True))
    session = await harness.session()
    run = await harness.service.create(session.id, "More", [positive()], DiscoverySettings())
    await harness.executor.started.wait()
    state = harness.service.active[run.id]

    answer = await harness.service.cancel(run.id)
    assert state.cancelled()
    await harness.idle()

    assert answer.status == "running"
    assert (await stored(harness, run.id)).status == "cancelled"
    assert await statuses(harness, run.id) == ["queued", "running", "cancelled"]
    assert harness.service.cancelled == set()


async def test_cancel_of_a_run_that_is_not_active_here() -> None:
    harness = Harness()
    session = await harness.session()
    finished = DiscoveryRun(session_id=session.id, input=DiscoveryRunInput(), status="completed")
    orphan = DiscoveryRun(session_id=session.id, input=DiscoveryRunInput(), status="running")
    await harness.runs.save(finished)
    await harness.runs.save(orphan)

    for run in (finished, orphan):
        with pytest.raises(RunNotActiveError, match="not active"):
            await harness.service.cancel(run.id)
    with pytest.raises(RunNotFoundError):
        await harness.service.cancel(uuid4())


async def test_shutdown_interrupts_queue_without_starting_new_runs() -> None:
    harness = Harness(executor=FakeExecutor(gated=True))
    first, second = await harness.session(), await harness.session()
    active = await harness.service.create(first.id, "More", [positive()], DiscoverySettings())
    await harness.executor.started.wait()
    queued = await harness.service.create(second.id, "More", [positive()], DiscoverySettings())

    await harness.service.shutdown()

    assert (await stored(harness, active.id)).status == "cancelled"
    interrupted = await stored(harness, queued.id)
    assert (interrupted.status, interrupted.failure_code) == ("failed", "interrupted")
    assert [run_id for run_id, _ in harness.executor.calls] == [active.id]
    assert not harness.service.ready
    with pytest.raises(RunRejectedError, match="shutting down"):
        await harness.service.create(second.id, "More", [positive()], DiscoverySettings())


async def test_shutdown_interrupts_a_dispatched_run_waiting_to_start() -> None:
    allow_start = asyncio.Event()
    entering_job = asyncio.Event()
    stopping = asyncio.Event()

    class ObservedQueue(AsyncioRunQueue):
        async def submit(self, run_id: UUID, job: Job) -> int:
            async def observed_job() -> None:
                await allow_start.wait()
                entering_job.set()
                await job()

            return await super().submit(run_id, observed_job)

    harness = Harness(queue=ObservedQueue())
    session = await harness.session()
    run = await harness.service.create(session.id, "More", [positive()], DiscoverySettings())

    async def shutdown() -> None:
        stopping.set()
        await harness.service.shutdown()

    async with harness.service.lock:
        stop = asyncio.create_task(shutdown())
        await stopping.wait()
        allow_start.set()
        await entering_job.wait()
        assert harness.queue.queued() == []

    await stop

    interrupted = await stored(harness, run.id)
    assert (interrupted.status, interrupted.failure_code) == ("failed", "interrupted")
    assert interrupted.finished_at is not None
    assert await statuses(harness, run.id) == ["queued", "failed"]
    assert harness.executor.calls == []


async def test_shutdown_waits_for_finalization_after_repeated_cancellation() -> None:
    saving = asyncio.Event()
    allow_save = asyncio.Event()
    closing = asyncio.Event()

    class PausedRuns(MemoryRuns):
        async def save(self, run: DiscoveryRun) -> None:
            if run.status == "completed":
                saving.set()
                await allow_save.wait()
            await super().save(run)

    class ObservedQueue(AsyncioRunQueue):
        async def close(self) -> None:
            # Resume the test after the cancellation sent by close reaches the job.
            asyncio.get_running_loop().call_soon(closing.set)
            await super().close()

    harness = Harness(runs=PausedRuns(), queue=ObservedQueue())
    session = await harness.session()
    run = await harness.service.create(session.id, "More", [positive()], DiscoverySettings())
    await saving.wait()
    job = harness.queue.task
    assert job is not None
    assert (await harness.service.cancel(run.id)).status == "running"

    stop = asyncio.create_task(harness.service.shutdown())
    await closing.wait()
    finishing = not job.done()
    allow_save.set()
    await stop

    assert finishing
    assert (await stored(harness, run.id)).status == "completed"
    assert await statuses(harness, run.id) == ["queued", "running", "completed"]


async def test_shutdown_survives_an_unreadable_queued_run() -> None:
    harness = Harness(executor=FakeExecutor(gated=True), runs=FlakyRuns())
    first, second = await harness.session(), await harness.session()
    await harness.service.create(first.id, "More", [positive()], DiscoverySettings())
    await harness.executor.started.wait()
    await harness.service.create(second.id, "More", [positive()], DiscoverySettings())
    harness.runs.fail_get = True  # type: ignore[attr-defined]

    await harness.service.shutdown()

    assert harness.queue.closing


async def test_reconcile_interrupts_unfinished_runs() -> None:
    harness = Harness()
    session = await harness.session()
    runs = [
        DiscoveryRun(session_id=session.id, input=DiscoveryRunInput(), status=status)
        for status in ("queued", "running", "completed")
    ]
    for run in runs:
        await harness.runs.save(run)

    await harness.service.reconcile()

    assert [(await stored(harness, run.id)).status for run in runs] == [
        "failed",
        "failed",
        "completed",
    ]
    assert (await stored(harness, runs[0].id)).failure_code == "interrupted"
    assert await statuses(harness, runs[1].id) == ["failed"]


async def test_unsaved_run_is_still_reported() -> None:
    harness = Harness(runs=FlakyRuns())
    session = await harness.session()
    run = DiscoveryRun(session_id=session.id, input=DiscoveryRunInput(), status="running")
    await harness.runs.save(run)
    harness.runs.fail_save = True  # type: ignore[attr-defined]

    await harness.service.reconcile()

    assert await statuses(harness, run.id) == ["failed"]
    assert (await stored(harness, run.id)).status == "running"


async def test_diagnostic_failure_does_not_fail_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = Harness()

    async def broken(run_id: UUID, payload: dict[str, object]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(harness.diagnostics, "write", broken)
    session = await harness.session()

    run = await harness.service.create(session.id, "More", [positive()], DiscoverySettings())
    await harness.idle()

    assert (await stored(harness, run.id)).status == "completed"


async def test_run_whose_session_vanished_fails() -> None:
    harness = Harness()
    session = await harness.session()
    run = await harness.service.create(session.id, "More", [positive()], DiscoverySettings())
    del harness.sessions.sessions[session.id]

    await harness.idle()

    failed = await stored(harness, run.id)
    assert (failed.status, failed.failure_code) == ("failed", "process_failure")
    assert failed.failure_message == "SessionNotFoundError: Session not found"
    assert harness.executor.calls == []
    assert run.id not in harness.diagnostics.payloads


async def test_run_cancelled_while_starting(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = Harness()
    session = await harness.session()
    run = await harness.service.create(session.id, "More", [positive()], DiscoverySettings())

    async def cancelled(*_: object) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr("mixhound.services.runs.run_history", cancelled)
    await harness.idle()

    assert (await stored(harness, run.id)).status == "cancelled"


async def test_job_skips_a_run_that_is_no_longer_queued() -> None:
    harness = Harness()
    session = await harness.session()
    run = await harness.service.create(session.id, "More", [positive()], DiscoverySettings())
    finished = await stored(harness, run.id)
    finished.status = "failed"
    await harness.runs.save(finished)

    await harness.idle()

    assert harness.executor.calls == []


async def test_progress_of_the_active_run() -> None:
    harness = Harness(executor=FakeExecutor(gated=True))
    session = await harness.session()
    run = await harness.service.create(session.id, "More", [positive()], DiscoverySettings())
    await harness.executor.started.wait()

    progress = harness.service.progress(run.id)

    assert progress is not None
    assert (progress.stage, progress.timeout) == ("research", 600)
    assert harness.service.progress(uuid4()) is None
    harness.executor.gate.set()
    await harness.idle()
    assert harness.service.progress(run.id) is None


async def test_follow_streams_status_and_progress_until_the_run_finishes() -> None:
    harness = Harness(executor=FakeExecutor(gated=True))
    session = await harness.session()
    run = await harness.service.create(session.id, "More", [positive()], DiscoverySettings())

    async def collect() -> list[RunStatusEvent | RunProgress]:
        return [event async for event in await harness.service.follow(run.id)]

    follower = asyncio.create_task(collect())
    await harness.executor.started.wait()
    await asyncio.sleep(0.05)
    harness.executor.gate.set()
    events = await follower

    assert [event.status for event in events if isinstance(event, RunStatusEvent)] == [
        "queued",
        "running",
        "completed",
    ]
    assert any(isinstance(event, RunProgress) and event.stage == "research" for event in events)


async def test_follow_of_a_finished_run_replays_its_events() -> None:
    harness = Harness()
    session = await harness.session()
    run = await harness.service.create(session.id, "More", [positive()], DiscoverySettings())
    await harness.idle()

    events = [event async for event in await harness.service.follow(run.id)]

    assert [event.status for event in events] == ["queued", "running", "completed"]  # type: ignore[union-attr]


@pytest.mark.parametrize("status", ["completed", "running"])
async def test_follow_of_an_untracked_run_reads_it_once(status: str) -> None:
    harness = Harness()
    session = await harness.session()
    run = DiscoveryRun.model_validate(
        {"session_id": session.id, "input": DiscoveryRunInput(), "status": status}
    )
    await harness.runs.save(run)

    events = [event async for event in await harness.service.follow(run.id)]

    assert events == [RunStatusEvent.model_validate({"status": status})]


async def test_follow_flushes_events_emitted_while_untracking() -> None:
    harness = Harness(runs=FlakyRuns())
    session = await harness.session()
    run = DiscoveryRun(session_id=session.id, input=DiscoveryRunInput(), status="completed")
    await harness.runs.save(run)
    reads: list[UUID] = []

    def worker_reports(run_id: UUID) -> None:
        # The first read checks the run exists; the worker reports just before the second.
        reads.append(run_id)
        if len(reads) == 2:
            harness.events.emit(run)

    harness.runs.on_get = worker_reports  # type: ignore[attr-defined]

    events = [event async for event in await harness.service.follow(run.id)]

    assert events == [RunStatusEvent(status="completed")]


async def test_follow_of_an_unknown_run_is_not_found() -> None:
    with pytest.raises(RunNotFoundError):
        await Harness().service.follow(uuid4())


@pytest.mark.parametrize(
    ("scope", "fresh", "expected"),
    [
        ("project", False, {"Own", "Project"}),
        ("project", True, {"Project"}),
        ("investigation", False, {"Own"}),
        ("investigation", True, set()),
    ],
)
async def test_repeat_scope_snapshots_project_membership(
    scope: RepeatScope, fresh: bool, expected: set[str]
) -> None:
    observed: dict[str, str | None] = {}

    class CheckingExecutor(FakeExecutor):
        async def execute(self, state: RunState, history: RunHistory) -> dict[str, object]:
            run_input = state.run.input
            exclusions = exclusions_from_history(history, run_input)
            for artist in ("Own", "Project", "Other project"):
                for title in ("Original", "Different song"):
                    track = DiscoveryTrack(artist=artist, title=title)
                    observed[f"{artist}: {title}"] = exclusion_reason(track, run_input, exclusions)
            return await super().execute(state, history)

    harness = Harness(executor=CheckingExecutor())
    reference = positive()
    current = await harness.session(reference)
    project = await harness.session(reference)
    other = await harness.session(reference)
    for investigation, artist in ((current, "Own"), (project, "Project"), (other, "Other project")):
        if fresh and investigation.id == current.id:
            continue
        previous = DiscoveryRun(
            session_id=investigation.id,
            input=DiscoveryRunInput(),
            status="completed",
            results=[DiscoveryTrack(artist=artist, title="Original")],
        )
        investigation.run_ids.append(previous.id)
        await harness.sessions.save(investigation)
        await harness.runs.save(previous)

    project_ids = [project.id, current.id, project.id]
    settings = DiscoverySettings(repeat_scope=scope, exclude_previously_proposed_artists=True)
    run = await harness.service.create(
        current.id,
        "More",
        [reference],
        settings,
        refresh=fresh,
        project_investigation_ids=project_ids,
    )
    project_ids[:] = [other.id]
    settings.repeat_scope = "project" if scope == "investigation" else "investigation"
    await harness.idle()

    saved = await stored(harness, run.id)
    assert saved.input.settings.repeat_scope == scope
    assert saved.input.repeat_investigation_ids == (
        (current.id, project.id) if scope == "project" else (current.id,)
    )
    assert {
        key for key, reason in observed.items() if reason == "Previously proposed recording"
    } == {f"{artist}: Original" for artist in expected}
    assert {key for key, reason in observed.items() if reason == "Previously proposed artist"} == {
        f"{artist}: Different song" for artist in expected
    }
