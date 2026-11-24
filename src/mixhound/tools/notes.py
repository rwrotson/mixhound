from pydantic_ai import RunContext

from mixhound.models.research import ResearchCandidate
from mixhound.services.budgets import may_finish
from mixhound.services.evidence import Rejection, candidate_key, candidate_track, exclusion_reason
from mixhound.tools.deps import ToolDeps

# A suggestion, not a stop: the model may still follow strong paths it has left.
FINISH_HINT = (
    " Enough varied candidates: you may note the unresearched recordings you saw and answer."
)


def record_candidate(ctx: RunContext[ToolDeps], candidate: ResearchCandidate) -> str:
    """Record one scored candidate; this note is the candidate's only record.

    Recording the same recording again replaces its note. Excluded artists, references and
    recordings shown in earlier runs are refused.

    Args:
        candidate: The candidate with every field filled in.
    """
    reply, _ = note_candidate(ctx.deps, candidate)
    return reply


def note_candidate(deps: ToolDeps, candidate: ResearchCandidate) -> tuple[str, bool]:
    """Record either fresh or reused evidence using the same limits and filters."""
    run_input = deps.state.run.input
    track = candidate_track(candidate, {reference.id for reference in run_input.references})
    deps.state.check()
    reason = exclusion_reason(track, run_input, deps.state.exclusions)
    if reason is None:
        reason = deps.state.history_rejection(track, "record_candidate")
    if reason:
        deps.state.rejections.append(Rejection(track.artist, track.title, reason, "dropped"))
        return f"Not noted: {reason}; the server never shows it. Look elsewhere.", False
    key = candidate_key(candidate)
    if key in deps.notes:
        deps.notes[key] = candidate
        return f"Updated #{list(deps.notes).index(key) + 1}.", True
    if not deps.take("record_candidate"):
        return "Candidate limit reached; stop researching and answer.", False
    deps.notes[key] = candidate
    deps.report()
    reply = f"Noted #{len(deps.notes)} ({len(deps.notes)} noted)."
    artists = [
        note.artist
        for note in deps.notes.values()
        if not deps.state.exclusions.is_upgrade(
            candidate_track(note, {reference.id for reference in run_input.references})
        )
    ]
    minimum = deps.call.min_searches
    if deps.state.sparse:
        minimum += min(6, (minimum + 2) // 3)
    if may_finish(artists, deps.call.target, deps.searches, minimum):
        reply += FINISH_HINT
    return reply, True
