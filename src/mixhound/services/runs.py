import asyncio
import copy
import logging
from collections.abc import AsyncIterator, Callable
from typing import Protocol
from uuid import UUID

from mixhound.memory.context import (
    RunHistory,
    feedback_snapshot,
    repeat_investigations,
    run_history,
)
from mixhound.memory.repository import (
    DiagnosticsRepository,
    ResearchRecordRepository,
    RunRepository,
    SessionRepository,
)
from mixhound.models.domain import (
    DiscoveryReference,
    DiscoveryRun,
    DiscoveryRunInput,
    DiscoverySettings,
    Investigation,
    SonicProfile,
    now_utc,
)
from mixhound.models.research import ResearchOutput
from mixhound.models.research_artifacts import ResearchRecord, ResearchStage
from mixhound.models.responses import DebugCandidatesOut
from mixhound.models.state import RunProgress, RunStatusEvent
from mixhound.services.cache import run_reuse
from mixhound.services.errors import ConflictError, InvalidInputError
from mixhound.services.exclusions import metadata_key
from mixhound.services.ports import RunQueue
from mixhound.services.research_contexts import ResearchContextGraphs, ResearchContextService
from mixhound.services.research_reuse import reference_keys, research_intent
from mixhound.services.run_events import RunEvents
from mixhound.services.run_state import RunState
from mixhound.services.run_trace import RunTrace, observe, trace_scope
from mixhound.services.sessions import require_run, require_session, update_session

log = logging.getLogger(__name__)

ACTIVE_STATUSES = frozenset({"queued", "running"})
# How often a follower re-reads the progress of an active run.
FOLLOW_SECONDS = 1.0


class RunExecutor(Protocol):
    """Runs one run's stages and records on the run how it ended."""

    async def execute(self, state: RunState, history: RunHistory) -> dict[str, object]:
        """Run every stage and return the run's diagnostic."""
        ...


class InvalidResearchInputError(InvalidInputError):
    """A run request lacks usable instructions or a positive reference."""


class RunRejectedError(ConflictError):
    """A run cannot be accepted now."""


class RunNotActiveError(ConflictError):
    """A run is no longer queued or running here."""


class RunService:
    """Creates, queues, executes, cancels and follows runs, and recovers abandoned ones."""

    def __init__(  # noqa: PLR0913 - one parameter per injected collaborator
        self,
        sessions: SessionRepository,
        runs: RunRepository,
        diagnostics: DiagnosticsRepository,
        queue: RunQueue,
        executor: RunExecutor,
        *,
        events: RunEvents,
        research_contexts: ResearchContextService | None = None,
        graphs: ResearchContextGraphs | None = None,
        research: ResearchRecordRepository | None = None,
        owner: bool = True,
        trace_factory: Callable[[str], RunTrace] | None = None,
        debug_reader: Callable[[UUID], DebugCandidatesOut] | None = None,
        release: str | None = None,
        default_model: str | None = None,
        follow_seconds: float = FOLLOW_SECONDS,
    ) -> None:
        self.sessions = sessions
        self.runs = runs
        self.diagnostics = diagnostics
        self.queue = queue
        self.executor = executor
        self.events = events
        self.research_contexts = research_contexts
        self.graphs = graphs
        self.research = research
        # False when another process owns the stored runs: this one must not change them.
        self.owner = owner
        self.follow_seconds = follow_seconds
        self.closing = False
        self.trace_factory = trace_factory
        self.debug_reader = debug_reader
        self.release = release
        self.default_model = default_model
        self.traces: dict[UUID, RunTrace] = {}
        # Serialises run creation, cancellation and shutdown with the start of a queued run.
        self.lock = asyncio.Lock()
        # A dispatched job can still be waiting for this lock before it starts.
        self.pending: dict[UUID, None] = {}
        self.active: dict[UUID, RunState] = {}
        self.cancelled: set[UUID] = set()

    @property
    def ready(self) -> bool:
        """Whether new runs are accepted."""
        return self.owner and not self.closing

    async def create(  # noqa: PLR0913 - keep project history and refresh optional for callers
        self,
        session_id: UUID,
        instructions: str,
        references: list[DiscoveryReference],
        settings: DiscoverySettings,
        *,
        refresh: bool = False,
        project_investigation_ids: list[UUID] | None = None,
    ) -> DiscoveryRun:
        """Snapshot the session's feedback and queue a new run."""
        async with self.lock:
            if not self.owner:
                raise RunRejectedError("Another process owns the runs")
            if self.closing:
                raise RunRejectedError("Research is shutting down")
            session = await require_session(self.sessions, session_id)
            if not instructions.strip() or not any(
                reference.polarity == "positive" for reference in references
            ):
                raise InvalidResearchInputError("A prompt and a positive reference are required")
            previous_runs = await self._previous_runs(session)
            run = DiscoveryRun(
                session_id=session_id,
                input=DiscoveryRunInput(
                    references=copy.deepcopy(
                        [item for item in references if item.polarity != "neutral"]
                    ),
                    instructions=instructions.strip(),
                    settings=settings.model_copy(deep=True),
                    repeat_investigation_ids=repeat_investigations(
                        session_id, settings.repeat_scope, project_investigation_ids
                    ),
                    feedback=feedback_snapshot(previous_runs, session),
                    refinement=bool(session.run_ids),
                    refresh=refresh,
                ),
            )

            # The job waits for this lock, so it starts only after the run is stored.
            position = await self.queue.submit(run.id, lambda: self._execute(run.id))
            try:
                if self.research_contexts is not None:
                    await self.research_contexts.attach(session)
                await self.runs.save(run)
                await self._attach_run(session, run.id)
            except BaseException:
                await self.queue.cancel(run.id)
                raise
            self.pending[run.id] = None
            self._queue_trace(run, position)
            self.events.emit(run, position)
            return run

    async def _previous_runs(self, session: Investigation) -> list[DiscoveryRun]:
        found: dict[UUID, DiscoveryRun] = {}
        for run_id in dict.fromkeys(session.run_ids):
            previous = await self.runs.get(run_id)
            if previous is None:
                continue
            if previous.status in ACTIVE_STATUSES:
                raise RunRejectedError("Session already has an active run")
            found[run_id] = previous
        return [found[run_id] for run_id in session.run_ids if run_id in found]

    async def _attach_run(self, session: Investigation, run_id: UUID) -> None:
        def attach(latest: Investigation) -> None:
            latest.run_ids.append(run_id)
            if latest.research_context_id is None:
                latest.research_context_id = session.research_context_id

        await update_session(self.sessions, session.id, attach)

    def _queue_trace(self, run: DiscoveryRun, position: int) -> None:
        if self.trace_factory is not None:
            trace = self.traces[run.id] = self.trace_factory(str(run.id))
            trace.record(
                "run.queued",
                {
                    "input": run.input,
                    "session_id": run.session_id,
                    "position": position,
                    "model": run.input.settings.model or self.default_model,
                    "release": self.release,
                },
            )

    async def get(self, run_id: UUID) -> DiscoveryRun:
        """Return one run."""
        return await require_run(self.runs, run_id)

    async def debug_candidates(self, run_id: UUID) -> DebugCandidatesOut:
        """Read diagnostics only once the run has finished."""
        run = await self.get(run_id)
        if self.debug_reader is None or run.status in ACTIVE_STATUSES:
            return DebugCandidatesOut()
        return await asyncio.to_thread(self.debug_reader, run_id)

    def progress(self, run_id: UUID) -> RunProgress | None:
        """The active run's stage and live research counts; None unless it runs here."""
        state = self.active.get(run_id)
        if state is None:
            return None
        return state.progress(state.run.input.settings.minutes * 60)

    async def cancel(self, run_id: UUID) -> DiscoveryRun:
        """Cancel a queued or running run and return its stored state."""
        async with self.lock:
            run = await require_run(self.runs, run_id)
            if run.status not in ACTIVE_STATUSES:
                raise RunNotActiveError("Run is not active")
            if run_id in self.active:
                # The executor records the cancellation and the job stores it.
                self.cancelled.add(run_id)
                if trace := self.traces.get(run_id):
                    trace.record("run.cancel_requested", {})
                await self.queue.cancel(run_id)
                return run
            if not await self.queue.cancel(run_id):
                raise RunNotActiveError("Run is not active")
            self.pending.pop(run_id, None)
            run.status, run.finished_at = "cancelled", now_utc()
            saved = await self._store(run)
            self._close_trace(run, saved)
            return run

    async def follow(self, run_id: UUID) -> AsyncIterator[RunStatusEvent | RunProgress]:
        """Check the run exists and return its event stream."""
        await require_run(self.runs, run_id)
        return self._follow(run_id)

    async def _follow(self, run_id: UUID) -> AsyncIterator[RunStatusEvent | RunProgress]:
        """Yield the run's status events, and its progress while it runs, until it finishes.

        While this process tracks the run, events come from memory; the stored run is read
        once, when the run is no longer tracked and no terminal status was reported.
        """
        sent = 0
        progress: RunProgress | None = None
        while True:
            history = self.events.history(run_id)
            for event in history[sent:]:
                yield event
            sent = len(history)
            if history and history[-1].terminal:
                return
            if self.queue.tracked(run_id) or run_id in self.active:
                current = self.progress(run_id)
                if current is not None and current != progress:
                    progress = current
                    yield current
                await self.events.wait(run_id, self.follow_seconds)
                continue
            run = await self.runs.get(run_id)
            # Events emitted between the history read and untracking.
            history = self.events.history(run_id)
            for event in history[sent:]:
                yield event
            # A finished run without history, or an active status no worker here owns.
            if run is not None and not (history and history[-1].terminal):
                yield RunStatusEvent(status=run.status, failure_code=run.failure_code)
            return

    async def reconcile(self) -> None:
        """Mark runs a previous process left queued or running as interrupted."""
        for run in await self.runs.unfinished():
            if not self.queue.tracked(run.id):
                await self._interrupt(run)

    async def shutdown(self) -> None:
        """Stop accepting runs, cancel the active one and interrupt the queued ones."""
        async with self.lock:
            self.closing = True
            self.cancelled.update(self.active)
        await self.queue.close()
        async with self.lock:
            for run_id in self.pending:
                try:
                    run = await self.runs.get(run_id)
                    if run is not None and run.status == "queued":
                        await self._interrupt(run)
                except Exception:
                    log.exception("run_interrupt_failed run=%s", run_id)
            self.pending.clear()

    async def _execute(self, run_id: UUID) -> None:
        """Run one queued run and store how it ended."""
        async with self.lock:
            if self.closing:
                return
            run = await self.runs.get(run_id)
            self.pending.pop(run_id, None)
            if run is None or run.status != "queued":
                return
            state = RunState(run, cancelled=lambda: run_id in self.cancelled)
            self.active[run_id] = state
        try:
            with trace_scope(self.traces.get(run_id)):
                diagnostic = await self._run(state)
                # Keep archive and run finalization together during shutdown.
                finish = asyncio.create_task(self._finish(state, diagnostic))
                try:
                    await asyncio.shield(finish)
                except asyncio.CancelledError:
                    # Keep the queue job alive even if cancellation arrives again.
                    while not finish.done():
                        try:
                            await asyncio.shield(finish)
                        except asyncio.CancelledError:
                            continue
                    finish.result()
                    raise
        finally:
            self.active.pop(run_id, None)
            self.cancelled.discard(run_id)

    async def _run(self, state: RunState) -> dict[str, object]:
        """Mark the run running, load its session and history and execute it."""
        run = state.run
        try:
            run.status = "running"
            await self.runs.save(run)
            self.events.emit(run)
            observe("run.running", status=run.status)
            session = await require_session(self.sessions, run.session_id)
            state.research_context_id = session.research_context_id
            history = await run_history(self.sessions, self.runs, run, state.research_context_id)
            await self._load_research(state, history)
            state.checkpoint = lambda: self._save_research(state)
            if self.graphs is not None and state.research_context_id is not None:
                try:
                    state.research_context_graph = await self.graphs.load(
                        state.research_context_id, history
                    )
                except Exception:
                    log.exception("research_context_graph_read_failed run=%s", run.id)
            observe(
                "run.context",
                history=history,
                prior_research=state.prior_research,
                research_context_id=state.research_context_id,
                graph=state.research_context_graph,
            )
        except asyncio.CancelledError:
            run.status, run.finished_at = "cancelled", now_utc()
            return {}
        except Exception as error:
            log.exception("run_start_failed run=%s", run.id)
            run.status, run.failure_code = "failed", "process_failure"
            run.failure_message = f"{type(error).__name__}: {error}"[:500]
            run.finished_at = now_utc()
            return {}
        with run_reuse(state.research_context_id, refresh=run.input.refresh, hit=state.reused):
            return await self.executor.execute(state, history)

    async def _load_research(self, state: RunState, history: RunHistory) -> None:
        project = state.research_context_id
        if self.research is None or project is None or state.run.input.refresh:
            return
        prior = sorted(history.research_runs, key=lambda item: item.created_at, reverse=True)
        current = set(reference_keys(state.run).values())
        deep = state.run.input.settings.depth == "deep"
        references = {run.id: reference_keys(run) for run in prior}
        matching = {
            run_id for run_id, keys in references.items() if current.intersection(keys.values())
        }
        ids = [run_id for run_id in references if deep or run_id in matching]
        try:
            records = await self.research.read(project, ids)
            # Rebuild reference keys from the immutable inputs after identity rules change.
            state.prior_research = [
                record.model_copy(update={"references": references[record.run_id]})
                for record in records
                if record.run_id in matching
            ]
            if deep:
                state.prior_exploration = [record.exploration for record in records]
        except Exception:
            log.exception("investigation_research_read_failed run=%s", state.run.id)

    async def _save_research(self, state: RunState) -> None:
        project = state.research_context_id
        if self.research is None or project is None:
            return
        stages = dict(state.research_stages)
        for name, notes in state.draft_notes.items():
            if name not in stages:
                stages[name] = ResearchStage(
                    name=name,
                    complete=False,
                    output=ResearchOutput(sonic_profile=SonicProfile(), candidates=notes),
                )
        if not stages and state.run.input.settings.depth != "deep":
            return
        run = state.run
        record = ResearchRecord(
            run_id=run.id,
            intent=research_intent(run),
            references=reference_keys(run),
            stages=list(stages.values()),
            verified=state.checked_research | {metadata_key(track) for track in run.results},
            exploration=state.exploration,
        )
        try:
            await self.research.write(project, record)
        except Exception:
            observe("run.research_write_failed")
            log.exception("investigation_research_write_failed run=%s", run.id)

    async def _finish(self, state: RunState, diagnostic: dict[str, object]) -> None:
        """Store the diagnostic, then the run; a diagnostic failure does not fail the run."""
        run = state.run
        if diagnostic:
            try:
                await self.diagnostics.write(run.id, diagnostic)
            except Exception:
                observe("run.diagnostic_write_failed")
                log.exception("run_diagnostic_write_failed run=%s", run.id)
        saved = await self._store(run)
        if saved:
            await self._save_research(state)
        if saved and self.graphs is not None and state.research_context_id is not None:
            try:
                await self.graphs.save(state.research_context_id, run, state.observed_graph)
            except Exception:
                observe("run.graph_write_failed")
                log.exception("research_context_graph_write_failed run=%s", run.id)
        self._close_trace(run, saved)

    def _close_trace(self, run: DiscoveryRun, saved: bool) -> None:
        if trace := self.traces.pop(run.id, None):
            trace.record("run.output", {"run": run})
            trace.record(
                "run.finished",
                {
                    "status": run.status,
                    "failure_code": run.failure_code,
                    "stored": saved,
                    "lost": trace.lost,
                },
            )

    async def _interrupt(self, run: DiscoveryRun) -> None:
        """Mark a run failed as interrupted."""
        run.status, run.failure_code, run.finished_at = "failed", "interrupted", now_utc()
        saved = await self._store(run)
        self._close_trace(run, saved)

    async def _store(self, run: DiscoveryRun) -> bool:
        """Save the run and report its status, even when saving fails."""
        saved = False
        try:
            await self.runs.save(run)
            saved = True
        except Exception:
            log.exception("run_update_failed run=%s", run.id)
        self.events.emit(run)
        return saved
