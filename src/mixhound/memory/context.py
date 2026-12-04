from collections import defaultdict
from dataclasses import dataclass
from uuid import UUID

from mixhound.memory.repository import RunRepository, SessionRepository
from mixhound.models.domain import (
    DiscoveryRun,
    DiscoveryTrack,
    FeedbackState,
    Investigation,
    RepeatScope,
)


@dataclass(frozen=True)
class RunHistory:
    """Earlier runs and every track they proposed."""

    runs: list[DiscoveryRun]
    tracks: list[DiscoveryTrack]
    context_runs: list[DiscoveryRun] | None = None

    @property
    def research_runs(self) -> list[DiscoveryRun]:
        """Earlier runs that contributed to the research context."""
        return self.runs if self.context_runs is None else self.context_runs


def repeat_investigations(
    investigation_id: UUID, scope: RepeatScope, project_ids: list[UUID] | None
) -> tuple[UUID, ...]:
    """Snapshot the investigations that contribute repeat history."""
    if scope == "project" and project_ids:
        return tuple(dict.fromkeys([investigation_id, *project_ids]))
    return (investigation_id,)


async def run_history(
    sessions: SessionRepository,
    runs: RunRepository,
    run: DiscoveryRun,
    research_context_id: UUID | None = None,
) -> RunHistory:
    """Load earlier proposals in scope and runs in the shared research context."""
    repeat_ids = {*run.input.repeat_investigation_ids, run.investigation_id}
    previous: list[DiscoveryRun] = []
    context_runs: list[DiscoveryRun] = []
    for investigation in await sessions.list():
        in_repeat_scope = investigation.id in repeat_ids
        in_context = investigation.id == run.investigation_id or (
            research_context_id is not None
            and investigation.research_context_id == research_context_id
        )
        if not (in_repeat_scope or in_context):
            continue
        for run_id in investigation.run_ids:
            if run_id == run.id:
                continue
            found = await runs.get(run_id)
            if found is None or found.created_at > run.created_at:
                continue
            if in_repeat_scope:
                previous.append(found)
            if in_context:
                context_runs.append(found)
    return RunHistory(
        runs=previous,
        tracks=[track for old in previous for track in old.results + old.unverified_leads],
        context_runs=context_runs,
    )


def feedback_snapshot(runs: list[DiscoveryRun], session: Investigation) -> list[dict[str, object]]:
    """Marks, notes and exclusions on earlier results of the session."""
    states: defaultdict[UUID, FeedbackState] = defaultdict(FeedbackState)
    for event in session.feedback_events:
        states[event.track_id].apply(event)

    snapshot: list[dict[str, object]] = []
    for prior in runs:
        for track in prior.results + prior.unverified_leads:
            state = states.get(track.id)
            if state is None:
                continue
            marked = state.polarity != "neutral"
            if marked or state.excluded or state.avoid_similar or state.tags:
                snapshot.append(
                    {
                        "artist": track.artist,
                        "title": track.title,
                        "polarity": state.polarity,
                        "weight": state.weight if marked else None,
                        "reason": state.text if marked else None,
                        "excluded": state.excluded,
                        "avoid_similar": state.avoid_similar,
                        "tags": state.tags.copy(),
                        "audio": track.audio_features if marked else None,
                        **(
                            {"version_qualifier": track.version_qualifier}
                            if track.version_qualifier
                            else {}
                        ),
                        **(
                            {"external_recording_id": track.external_recording_id}
                            if track.external_recording_id
                            else {}
                        ),
                        **({"isrc": track.isrc} if track.isrc else {}),
                    },
                )
    return snapshot
