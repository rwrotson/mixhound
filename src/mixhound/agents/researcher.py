from pydantic_ai import Agent

from mixhound.agents.clock import clock
from mixhound.agents.history import history
from mixhound.agents.telemetry import telemetry
from mixhound.models.research import ResearchSummary
from mixhound.tools.catalog import describe_recording
from mixhound.tools.deps import ToolDeps
from mixhound.tools.notes import prepare_next_step, record_candidate, record_next_step
from mixhound.tools.web import fetch_page, search_web


def build_researcher() -> Agent[ToolDeps, ResearchSummary]:
    """The research agent; model, instructions and limits come with each run."""
    agent: Agent[ToolDeps, ResearchSummary] = Agent(
        output_type=ResearchSummary,
        deps_type=ToolDeps,
        tools=[
            search_web,
            fetch_page,
            describe_recording,
            record_candidate,
        ],
        capabilities=[history(), clock(), telemetry()],
        name="researcher",
    )
    agent.tool(prepare=prepare_next_step)(record_next_step)
    return agent
