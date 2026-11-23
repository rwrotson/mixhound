from uuid import UUID

from mixhound.memory.repository import InvestigationRepository
from mixhound.models.domain import Investigation
from mixhound.services.errors import NotFoundError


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
