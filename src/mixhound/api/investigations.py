from uuid import UUID

from fastapi import APIRouter

from mixhound.api.deps import InvestigationsDep
from mixhound.models.requests import InvestigationIn
from mixhound.models.responses import InvestigationOut

router = APIRouter(tags=["investigations"], prefix="/investigations")


@router.get("")
async def list_investigations(investigations: InvestigationsDep) -> list[InvestigationOut]:
    """List investigations in creation order."""
    return [InvestigationOut.model_validate(item) for item in await investigations.list_all()]


@router.post("", status_code=201)
async def create(payload: InvestigationIn, investigations: InvestigationsDep) -> InvestigationOut:
    """Create an investigation."""
    return InvestigationOut.model_validate(await investigations.create(payload.title))


@router.get("/{investigation_id}")
async def get(investigation_id: UUID, investigations: InvestigationsDep) -> InvestigationOut:
    """Return one investigation."""
    return InvestigationOut.model_validate(await investigations.get(investigation_id))
