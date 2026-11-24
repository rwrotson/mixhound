from collections.abc import Callable
from uuid import UUID

from mixhound.infrastructure.storage.records import ACTIVE_STATUSES, check_run_update
from mixhound.models.domain import DiscoveryRun, DiscoverySession, DiscoverySettings, Investigation
from mixhound.models.investigation_research import InvestigationResearch
from mixhound.services.graph.snapshot import GraphSnapshot


class MemoryInvestigations:
    """Investigation metadata kept in process memory."""

    def __init__(self) -> None:
        self.investigations: dict[UUID, Investigation] = {}

    async def list(self) -> list[Investigation]:
        """Return independent copies in creation order."""
        return [
            item.model_copy(deep=True)
            for item in sorted(
                self.investigations.values(), key=lambda item: (item.created_at, item.id)
            )
        ]

    async def get(self, investigation_id: UUID) -> Investigation | None:
        """Return a copy of the requested investigation."""
        item = self.investigations.get(investigation_id)
        return item.model_copy(deep=True) if item is not None else None

    async def save(self, investigation: Investigation) -> None:
        """Store a copy of an investigation."""
        self.investigations[investigation.id] = investigation.model_copy(deep=True)


class MemoryInvestigationGraphs:
    """Keep investigation graph snapshots in memory."""

    def __init__(self) -> None:
        self.graphs: dict[UUID, GraphSnapshot] = {}

    async def get(self, investigation_id: UUID) -> GraphSnapshot:
        """Return an independent snapshot."""
        snapshot = self.graphs.get(investigation_id)
        return snapshot.model_copy(deep=True) if snapshot is not None else GraphSnapshot()

    async def update(self, investigation_id: UUID, change: Callable[[GraphSnapshot], None]) -> None:
        """Apply a synchronous change before replacing the stored snapshot."""
        snapshot = await self.get(investigation_id)
        change(snapshot)
        self.graphs[investigation_id] = snapshot


class MemoryInvestigationResearch:
    """Keep reusable research artifacts in process memory."""

    def __init__(self) -> None:
        self.records: dict[tuple[UUID, UUID], InvestigationResearch] = {}

    async def read(
        self, investigation_id: UUID, run_ids: list[UUID]
    ) -> list[InvestigationResearch]:
        """Return independent copies of the requested records."""
        return [
            record.model_copy(deep=True)
            for run_id in run_ids
            if (record := self.records.get((investigation_id, run_id))) is not None
        ]

    async def write(self, investigation_id: UUID, record: InvestigationResearch) -> None:
        """Store a detached stage record."""
        key = investigation_id, record.run_id
        if older := self.records.get(key):
            record = record.with_progress_from(older)
        self.records[key] = record.model_copy(deep=True)


class MemorySessions:
    """Sessions kept in process memory."""

    def __init__(self) -> None:
        self.settings = DiscoverySettings()
        self.sessions: dict[UUID, DiscoverySession] = {}

    async def default_settings(self) -> DiscoverySettings:
        """Return the settings new sessions start from."""
        return self.settings.model_copy(deep=True)

    async def save_default_settings(self, settings: DiscoverySettings) -> None:
        """Replace the settings new sessions start from."""
        self.settings = settings.model_copy(deep=True)

    async def list(self) -> list[DiscoverySession]:
        """Return every session, oldest first."""
        return [session.model_copy(deep=True) for session in self.sessions.values()]

    async def get(self, session_id: UUID) -> DiscoverySession | None:
        """Return a session, or None when it does not exist."""
        session = self.sessions.get(session_id)
        return session.model_copy(deep=True) if session else None

    async def save(self, session: DiscoverySession) -> None:
        """Create or replace a session."""
        self.sessions[session.id] = session.model_copy(deep=True)


class MemoryRuns:
    """Runs kept in process memory."""

    def __init__(self) -> None:
        self.runs: dict[UUID, DiscoveryRun] = {}

    async def get(self, run_id: UUID) -> DiscoveryRun | None:
        """Return a run, or None when it does not exist."""
        run = self.runs.get(run_id)
        return run.model_copy(deep=True) if run else None

    async def save(self, run: DiscoveryRun) -> None:
        """Create or replace a run; its input never changes after creation."""
        check_run_update(self.runs.get(run.id), run)
        self.runs[run.id] = run.model_copy(deep=True)

    async def unfinished(self) -> list[DiscoveryRun]:
        """Return runs left queued or running."""
        return [
            run.model_copy(deep=True) for run in self.runs.values() if run.status in ACTIVE_STATUSES
        ]


class MemoryDiagnostics:
    """Diagnostics kept in process memory."""

    def __init__(self) -> None:
        self.payloads: dict[UUID, dict[str, object]] = {}

    async def write(self, run_id: UUID, payload: dict[str, object]) -> None:
        """Store the diagnostic of a run."""
        self.payloads[run_id] = payload
