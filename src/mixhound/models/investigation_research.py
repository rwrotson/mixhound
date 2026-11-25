from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from pydantic import Field

from mixhound.models.domain import Record
from mixhound.models.research import ResearchOutput


class ResearchStage(Record):
    """The output of one investigation stage, including usable partial notes."""

    name: str
    complete: bool
    output: ResearchOutput


@dataclass(frozen=True)
class Origin:
    """A recording's route, stable reference keys and sourced excerpt."""

    route: str
    references: tuple[str, ...]
    url: str | None
    excerpt: str | None = None


@dataclass(frozen=True)
class ExplorationLead:
    """A direction to explore with its route and optional reference attribution."""

    route: str
    direction: str
    url: str | None = None
    reference: str | None = None
    catalog_id: tuple[str, str] | None = None


@dataclass(frozen=True)
class BranchYield:
    """New recordings and sources attributable to one expanded direction."""

    lead: ExplorationLead
    recordings: int
    sources: int


class Exploration(Record):
    """Run-local exploration progress stored under its investigation."""

    leads: list[ExplorationLead] = Field(default_factory=list)
    queries: set[str] = Field(default_factory=set)
    pages: set[str] = Field(default_factory=set)
    expanded: set[ExplorationLead] = Field(default_factory=set)
    provenance: dict[str, set[Origin]] = Field(default_factory=dict)
    yields: dict[str, tuple[int, int]] = Field(default_factory=dict)
    branch_yields: list[BranchYield] = Field(default_factory=list)

    def merge(self, newer: Exploration) -> None:
        """Combine observations idempotently when saving or resuming an artifact."""
        self.leads = list(dict.fromkeys((*self.leads, *newer.leads)))
        self.queries.update(newer.queries)
        self.pages.update(newer.pages)
        self.expanded.update(newer.expanded)
        for key, origins in newer.provenance.items():
            self.provenance.setdefault(key, set()).update(origins)
        for route, (candidates, sources) in newer.yields.items():
            old_candidates, old_sources = self.yields.get(route, (0, 0))
            self.yields[route] = max(candidates, old_candidates), max(sources, old_sources)
        branches = {item.lead: item for item in (*self.branch_yields, *newer.branch_yields)}
        self.branch_yields = list(branches.values())


class InvestigationResearch(Record):
    """Reusable stage evidence and the context required to interpret it."""

    run_id: UUID
    intent: str
    references: dict[str, str]
    stages: list[ResearchStage]
    verified: set[str] = Field(default_factory=set)
    exploration: Exploration = Field(default_factory=Exploration)

    def with_progress_from(self, older: InvestigationResearch) -> InvestigationResearch:
        """Keep checkpoints that preceded this save of the same run."""
        stages = {stage.name: stage for stage in older.stages}
        for stage in self.stages:
            if stage.name not in stages or stage.complete or not stages[stage.name].complete:
                stages[stage.name] = stage
        exploration = older.exploration.model_copy(deep=True)
        exploration.merge(self.exploration)
        return self.model_copy(
            update={
                "stages": list(stages.values()),
                "verified": older.verified | self.verified,
                "exploration": exploration,
            }
        )
