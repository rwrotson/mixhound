import logging
from uuid import UUID

from mixhound.memory.context import RunHistory
from mixhound.memory.repository import ResearchContextGraphRepository, ResearchContextRepository
from mixhound.models.domain import DiscoveryRun, Investigation, ResearchContext
from mixhound.services.errors import NotFoundError
from mixhound.services.graph.model import Graph
from mixhound.services.graph.publication import import_publication
from mixhound.services.graph.snapshot import GraphSnapshot

log = logging.getLogger(__name__)


class ResearchContextNotFoundError(NotFoundError):
    """An investigation does not exist."""


class ResearchContextService:
    """Manage research contexts that investigations can share."""

    def __init__(self, repository: ResearchContextRepository) -> None:
        self.repository = repository

    async def list_all(self) -> list[ResearchContext]:
        """Return research contexts in creation order."""
        return await self.repository.list()

    async def get(self, research_context_id: UUID) -> ResearchContext:
        """Load a research context."""
        context = await self.repository.get(research_context_id)
        if context is None:
            raise ResearchContextNotFoundError("Investigation not found")
        return context

    async def create(self, title: str) -> ResearchContext:
        """Start a new research context."""
        context = ResearchContext(title=title)
        await self.repository.save(context)
        return context

    async def attach(self, session: Investigation) -> UUID:
        """Assign a stable research context ID to a legacy investigation."""
        if session.research_context_id is None:
            context = await self.repository.get(session.id)
            if context is None:
                context = ResearchContext(id=session.id, title=session.name)
                await self.repository.save(context)
            session.research_context_id = context.id
        return session.research_context_id


class ResearchContextGraphs:
    """Recover published observations and merge completed work into the persistent graph."""

    def __init__(self, repository: ResearchContextGraphRepository[GraphSnapshot]) -> None:
        self.repository = repository

    async def load(self, research_context_id: UUID, history: RunHistory) -> GraphSnapshot:
        """Restore the graph, including any publications missed by an earlier write."""
        snapshot = await self.repository.get(research_context_id)
        missing = [
            run
            for run in history.research_runs
            if run.status == "completed" and run.id not in snapshot.published_runs
        ]
        if missing:

            def recover(stored: GraphSnapshot) -> None:
                for run in missing:
                    import_publication(stored, run)

            recover(snapshot)
            try:
                await self.repository.update(research_context_id, recover)
            except Exception:
                log.exception(
                    "research_context_graph_recovery_write_failed id=%s", research_context_id
                )
        return snapshot

    async def save(self, research_context_id: UUID, run: DiscoveryRun, graph: Graph | None) -> None:
        """Keep grounded facts even when the research stopped before publication."""

        def publish(stored: GraphSnapshot) -> None:
            if graph is not None:
                stored.merge(graph)
            import_publication(stored, run, graph)

        await self.repository.update(research_context_id, publish)
