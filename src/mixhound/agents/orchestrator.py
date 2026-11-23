from pydantic_ai import Agent, ModelRetry, RunContext

from mixhound.agents.clock import (
    WRAP_SHARE,
    BudgetExceededError,
    check_budget,
    clock,
    research_cost,
)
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
    agent = Agent(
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
    agent.output_validator(_review_catalog_quota)
    return agent


def _review_catalog_quota(ctx: RunContext[ToolDeps], output: ResearchSummary) -> ResearchSummary:
    deps = ctx.deps
    if (
        deps.workspace is None
        or ctx.retry
        or ctx.usage.requests + 2 > deps.call.requests
        or deps.elapsed() >= deps.call.seconds * WRAP_SHARE
        or not deps.room("describe_recording")
        or not deps.workspace.pending_catalog_research(deps.notes.values())
    ):
        return output
    try:
        check_budget(research_cost(ctx), deps.call.max_usd)
    except BudgetExceededError:
        return output
    raise ModelRetry(
        "Use describe_recording to check the pending catalog quota, then finish the summary. "
        "Keep a note only if a recording fits or is a useful unverified lead."
    )
