from collections.abc import Callable
from typing import Protocol
from uuid import UUID

from mixhound.models.domain import DiscoveryRun, DiscoverySession, DiscoverySettings, Investigation
from mixhound.models.investigation_research import InvestigationResearch


class InvestigationRepository(Protocol):
    """Stores metadata for investigations."""

    async def list(self) -> list[Investigation]:
        """Return the investigations in creation order."""
        ...

    async def get(self, investigation_id: UUID) -> Investigation | None:
        """Return an investigation, if it exists."""
        ...

    async def save(self, investigation: Investigation) -> None:
        """Store an investigation."""
        ...


class InvestigationGraphRepository[Snapshot](Protocol):
    """Atomically reads and updates the observations of one investigation."""

    async def get(self, investigation_id: UUID) -> Snapshot:
        """Read a detached snapshot, empty for a new investigation."""
        ...

    async def update(self, investigation_id: UUID, change: Callable[[Snapshot], None]) -> None:
        """Apply an update to the latest snapshot and commit it atomically."""
        ...


class InvestigationResearchRepository(Protocol):
    """Stores research artifacts separately from temporary diagnostics."""

    async def read(
        self, investigation_id: UUID, run_ids: list[UUID]
    ) -> list[InvestigationResearch]:
        """Load the corresponding artifacts of an investigation."""
        ...

    async def write(self, investigation_id: UUID, record: InvestigationResearch) -> None:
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

    async def list(self) -> list[DiscoverySession]:
        """Return every session, oldest first."""
        ...

    async def get(self, session_id: UUID) -> DiscoverySession | None:
        """Return a session, or None when it does not exist."""
        ...

    async def save(self, session: DiscoverySession) -> None:
        """Create or replace a session."""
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
