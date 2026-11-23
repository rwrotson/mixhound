from pydantic_ai import Agent

from mixhound.agents.clock import clock
from mixhound.agents.history import history
from mixhound.agents.telemetry import telemetry
from mixhound.models.research import ResearchSummary
from mixhound.tools.catalog import describe_recording
from mixhound.tools.deps import ToolDeps
from mixhound.tools.graph import expand, graph_neighbors
from mixhound.tools.notes import record_candidate
from mixhound.tools.orchestration import delegate_research, lookup_reference, verify_candidates
from mixhound.tools.reuse import reuse_candidate
from mixhound.tools.web import fetch_page, search_web


def build_orchestrator() -> Agent[ToolDeps, ResearchSummary]:
    """The discovery orchestrator; model, instructions and limits come with each run."""
    return Agent(
        output_type=ResearchSummary,
        deps_type=ToolDeps,
        tools=[
            lookup_reference,
            graph_neighbors,
            expand,
            describe_recording,
            search_web,
            fetch_page,
            verify_candidates,
            delegate_research,
            reuse_candidate,
            record_candidate,
        ],
        capabilities=[history(), clock(), telemetry()],
        name="orchestrator",
    )
