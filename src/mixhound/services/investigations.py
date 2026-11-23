import logging
from uuid import UUID

from mixhound.memory.context import RunHistory
from mixhound.memory.repository import InvestigationGraphRepository, InvestigationRepository
from mixhound.models.domain import DiscoveryRun, DiscoverySession, Investigation
from mixhound.services.errors import NotFoundError
from mixhound.services.graph.model import Graph
from mixhound.services.graph.publication import import_publication
from mixhound.services.graph.snapshot import GraphSnapshot

log = logging.getLogger(__name__)


class InvestigationNotFoundError(NotFoundError):
    """An investigation does not exist."""


class InvestigationService:
    """Manage the projects to which discovery sessions belong."""

    def __init__(self, repository: InvestigationRepository) -> None:
        self.repository = repository

    async def list_all(self) -> list[Investigation]:
        """Return investigations in creation order."""
        return await self.repository.list()

    async def get(self, investigation_id: UUID) -> Investigation:
        """Load a project's metadata."""
        investigation = await self.repository.get(investigation_id)
        if investigation is None:
            raise InvestigationNotFoundError("Investigation not found")
        return investigation

    async def create(self, title: str) -> Investigation:
        """Start a new project."""
        investigation = Investigation(title=title)
        await self.repository.save(investigation)
        return investigation

    async def attach(self, session: DiscoverySession) -> UUID:
        """Assign the stable project ID of a legacy session before its next run."""
        if session.investigation_id is None:
            investigation = await self.repository.get(session.id)
            if investigation is None:
                investigation = Investigation(id=session.id, title=session.name)
                await self.repository.save(investigation)
            session.investigation_id = investigation.id
        return session.investigation_id


class InvestigationGraphs:
    """Recover published observations and merge completed work into the persistent graph."""

    def __init__(self, repository: InvestigationGraphRepository[GraphSnapshot]) -> None:
        self.repository = repository

    async def load(
        self, investigation_id: UUID, history: RunHistory, session_id: UUID
    ) -> GraphSnapshot:
        """Restore the graph, including any publications missed by an earlier write."""
        snapshot = await self.repository.get(investigation_id)
        missing = [
            run
            for run in history.runs
            if run.status == "completed"
            and run.id not in snapshot.published_runs
            and (
                run.session_id == session_id
                or history.investigations.get(run.session_id) == investigation_id
            )
        ]
        if missing:

            def recover(stored: GraphSnapshot) -> None:
                for run in missing:
                    import_publication(stored, run)

            recover(snapshot)
            try:
                await self.repository.update(investigation_id, recover)
            except Exception:
                log.exception("investigation_graph_recovery_write_failed id=%s", investigation_id)
        return snapshot

    async def save(self, investigation_id: UUID, run: DiscoveryRun, graph: Graph | None) -> None:
        """Keep grounded facts even when the research stopped before publication."""

        def publish(stored: GraphSnapshot) -> None:
            if graph is not None:
                stored.merge(graph)
            import_publication(stored, run, graph)

        await self.repository.update(investigation_id, publish)
