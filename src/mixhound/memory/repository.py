from collections.abc import Callable
from typing import Protocol
from uuid import UUID

from mixhound.models.domain import DiscoveryRun, DiscoverySettings, Investigation, ResearchContext
from mixhound.models.research_artifacts import ResearchRecord


class ResearchContextRepository(Protocol):
    """Stores metadata for research_contexts."""

    async def list(self) -> list[ResearchContext]:
        """Return the investigations in creation order."""
        ...

    async def get(self, research_context_id: UUID) -> ResearchContext | None:
        """Return an investigation, if it exists."""
        ...

    async def save(self, investigation: ResearchContext) -> None:
        """Store an investigation."""
        ...


class ResearchContextGraphRepository[Snapshot](Protocol):
    """Atomically reads and updates the observations of one investigation."""

    async def get(self, research_context_id: UUID) -> Snapshot:
        """Read a detached snapshot, empty for a new investigation."""
        ...

    async def update(self, research_context_id: UUID, change: Callable[[Snapshot], None]) -> None:
        """Apply an update to the latest snapshot and commit it atomically."""
        ...


class ResearchRecordRepository(Protocol):
    """Stores research artifacts separately from temporary diagnostics."""

    async def read(self, research_context_id: UUID, run_ids: list[UUID]) -> list[ResearchRecord]:
        """Load the corresponding artifacts of an investigation."""
        ...

    async def write(self, research_context_id: UUID, record: ResearchRecord) -> None:
        """Store a run's stage results and partial notes."""
        ...


class SessionRepository(Protocol):
    """Stores sessions in creation order, and the default settings of new sessions."""

    async def default_settings(self) -> DiscoverySettings:
        """Return the settings new sessions start from."""
        ...

    async def save_default_settings(self, settings: DiscoverySettings) -> None:
        """Replace the settings new sessions start from."""
        ...

    async def list(self) -> list[Investigation]:
        """Return every session, oldest first."""
        ...

    async def get(self, session_id: UUID) -> Investigation | None:
        """Return a session, or None when it does not exist."""
        ...

    async def save(self, session: Investigation) -> None:
        """Create or replace a session."""
        ...

    async def update(
        self, session_id: UUID, change: Callable[[Investigation], None]
    ) -> Investigation | None:
        """Apply a change and timestamp atomically, or return None for a missing session."""
        ...


class RunRepository(Protocol):
    """Stores runs; a run's input never changes after creation."""

    async def get(self, run_id: UUID) -> DiscoveryRun | None:
        """Return a run, or None when it does not exist."""
        ...

    async def save(self, run: DiscoveryRun) -> None:
        """Create or replace a run."""
        ...

    async def unfinished(self) -> list[DiscoveryRun]:
        """Return runs left queued or running."""
        ...


class DiagnosticsRepository(Protocol):
    """Keeps one diagnostic document per run for a limited time."""

    async def write(self, run_id: UUID, payload: dict[str, object]) -> None:
        """Store the diagnostic of a run."""
        ...
