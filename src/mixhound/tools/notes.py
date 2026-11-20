from pydantic_ai import RunContext

from mixhound.models.research import ResearchCandidate
from mixhound.services.evidence import candidate_key
from mixhound.tools.deps import ToolDeps


def record_candidate(ctx: RunContext[ToolDeps], candidate: ResearchCandidate) -> str:
    """Record one scored candidate; this note is the candidate's only record.

    Recording the same recording again replaces its note.

    Args:
        candidate: The candidate with every field filled in.
    """
    deps = ctx.deps
    key = candidate_key(candidate)
    if key in deps.notes:
        deps.notes[key] = candidate
        return f"Updated #{list(deps.notes).index(key) + 1}."
    if not deps.take("record_candidate"):
        return "Candidate limit reached; stop researching and answer."
    deps.notes[key] = candidate
    deps.report()
    return f"Noted #{len(deps.notes)} ({len(deps.notes)} noted)."
