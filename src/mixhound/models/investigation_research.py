from uuid import UUID

from pydantic import Field

from mixhound.models.domain import Record
from mixhound.models.research import ResearchOutput


class ResearchStage(Record):
    """The output of one investigation stage, including usable partial notes."""

    name: str
    complete: bool
    output: ResearchOutput


class InvestigationResearch(Record):
    """Reusable stage evidence and the context required to interpret it."""

    run_id: UUID
    intent: str
    references: dict[str, str]
    stages: list[ResearchStage]
    verified: set[str] = Field(default_factory=set)
