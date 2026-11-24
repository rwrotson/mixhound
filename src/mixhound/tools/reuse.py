from typing import Annotated

from pydantic import Field
from pydantic_ai import RunContext
from pydantic_ai.framing import register_tag, wrap

from mixhound.services.research_reuse import prior_summary
from mixhound.tools.deps import ToolDeps
from mixhound.tools.notes import note_candidate

PRIOR_RESEARCH = register_tag("prior_research")


def prior_context(deps: ToolDeps) -> str:
    """Pass bounded, attributed prior-stage evidence to the orchestrator."""
    if deps.workspace is None or not deps.workspace.prior:
        return ""
    evidence = prior_summary(deps.workspace.prior)
    return (
        "\nUse the prior research below as evidence. Select compatible findings with "
        "reuse_candidate. Partial work or drafts still need assessment. Delegate only the "
        "work missing for the current request.\n" + wrap(PRIOR_RESEARCH, evidence)
    )


async def reuse_candidate(
    ctx: RunContext[ToolDeps],
    handle: str,
    score: Annotated[int | None, Field(ge=0, le=100)] = None,
    rationale: Annotated[str, Field(max_length=500)] = "",
) -> str:
    """Note a compatible prior finding with its saved source evidence.

    Supply a current similarity score and musical rationale for a draft or a changed task.
    """
    deps = ctx.deps
    deps.state.check()
    if handle in deps.reused_handles:
        return "Already reused. Look for a new recording."
    item = deps.workspace.prior.get(handle) if deps.workspace else None
    if item is None:
        return "Unknown prior research handle."
    assessment = rationale.strip()
    if (not item.verified or not item.same_intent) and (score is None or not assessment):
        return "Supply a current score and musical rationale for this finding."
    candidate = item.candidate.model_copy(deep=True)
    if score is not None and assessment:
        candidate.similarity_score = score
        candidate.similarities = [assessment]
        candidate.researched = True
    reply, accepted = note_candidate(deps, candidate)
    if accepted:
        deps.reused_handles.add(handle)
        deps.state.reused(f"stage:{item.stage}")
    return reply
