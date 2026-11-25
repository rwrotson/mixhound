from uuid import UUID

from fastapi import APIRouter

from mixhound.api.deps import ResearchContextsDep
from mixhound.models.requests import ResearchContextIn
from mixhound.models.responses import ResearchContextOut

router = APIRouter(tags=["investigations"], prefix="/investigations")


@router.get("")
async def list_investigations(investigations: ResearchContextsDep) -> list[ResearchContextOut]:
    """List investigations in creation order."""
    return [ResearchContextOut.model_validate(item) for item in await investigations.list_all()]


@router.post("", status_code=201)
async def create(
    payload: ResearchContextIn, investigations: ResearchContextsDep
) -> ResearchContextOut:
    """Create an investigation."""
    return ResearchContextOut.model_validate(await investigations.create(payload.title))


@router.get("/{investigation_id}")
async def get(investigation_id: UUID, investigations: ResearchContextsDep) -> ResearchContextOut:
    """Return one investigation."""
    return ResearchContextOut.model_validate(await investigations.get(investigation_id))
