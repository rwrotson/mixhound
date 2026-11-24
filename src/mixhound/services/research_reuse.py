from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from mixhound.models.domain import DiscoveryRun
from mixhound.models.investigation_research import Exploration, InvestigationResearch
from mixhound.models.research import ResearchCandidate
from mixhound.services.cache import fingerprint
from mixhound.services.evidence import candidate_key, candidate_track, exclusion_reason
from mixhound.services.exclusions import Exclusions, identity_keys
from mixhound.services.identity import recording_key

MAX_PRIOR_CANDIDATES = 12
MAX_PATH_CHARS = 100


def reference_keys(run: DiscoveryRun) -> dict[str, str]:
    """Map reference handles to recording identity across runs."""
    return {
        str(ref.id): recording_key(ref.artist, ref.title, qualifier=ref.version_qualifier)
        for ref in run.input.references
        if ref.polarity == "positive"
    }


def reference_yield(records: Sequence[Exploration]) -> Counter[str]:
    """Count distinct recordings found for each stable reference identity."""
    observations = {
        (reference, key)
        for record in records
        for key, origins in record.provenance.items()
        for origin in origins
        for reference in origin.references
    }
    return Counter(reference for reference, _ in observations)


def research_intent(run: DiscoveryRun) -> str:
    """Fingerprint the choice of references, preferences and settings that affect relevance."""
    return fingerprint(
        run.input.instructions,
        sorted(
            [
                ref.model_dump(mode="json", exclude={"id", "version"})
                for ref in run.input.references
            ],
            key=fingerprint,
        ),
        run.input.settings.model_dump(mode="json", exclude={"version"}),
        run.input.feedback,
    )


@dataclass(frozen=True)
class PriorCandidate:
    """A stage candidate remapped to the current references."""

    candidate: ResearchCandidate
    stage: str
    verified: bool
    complete: bool
    same_intent: bool


def prior_candidates(
    records: Sequence[InvestigationResearch], run: DiscoveryRun, exclusions: Exclusions
) -> dict[str, PriorCandidate]:
    """Find bounded, eligible material for the current references and remove duplicates."""
    if run.input.refresh:
        return {}
    current = reference_keys(run)
    current_ids = {ref.id for ref in run.input.references}
    intent = research_intent(run)
    options: list[PriorCandidate] = []
    for record in records:
        remap = {
            old: new
            for new, identity in current.items()
            for old, known in record.references.items()
            if identity == known
        }
        if remap:
            options.extend(_candidates(record, remap, intent))
    options.sort(key=lambda item: (not item.verified, not item.complete, not item.same_intent))
    picked: dict[str, PriorCandidate] = {}
    seen: set[str] = set()
    for item in options:
        key = candidate_key(item.candidate)
        track = candidate_track(item.candidate, current_ids)
        if (
            key in seen
            or exclusions.was_shown(identity_keys(track))
            or exclusion_reason(track, run.input, exclusions)
        ):
            continue
        seen.add(key)
        picked[f"p{len(picked) + 1}"] = item
        if len(picked) == MAX_PRIOR_CANDIDATES:
            break
    return picked


def _candidates(
    record: InvestigationResearch, remap: dict[str, str], intent: str
) -> list[PriorCandidate]:
    options = []
    for stage in record.stages:
        for candidate in stage.output.candidates:
            refs = [remap[key] for key in candidate.closest_reference_ids if key in remap]
            if not refs and (
                candidate.closest_reference_ids or remap.keys() != record.references.keys()
            ):
                continue
            mapped = candidate.model_copy(update={"closest_reference_ids": refs})
            options.append(
                PriorCandidate(
                    mapped,
                    stage.name,
                    candidate_key(candidate) in record.verified,
                    stage.complete,
                    record.intent == intent and remap.keys() == record.references.keys(),
                )
            )
    return options


def prior_summary(candidates: dict[str, PriorCandidate]) -> str:
    """Render compact, untrusted stage evidence for the orchestrator."""
    lines = []
    for handle, item in candidates.items():
        candidate = item.candidate
        status = "verified" if item.verified else "draft"
        path = candidate.discovery_paths[0].explanation if candidate.discovery_paths else ""
        detail = " ".join(path.split())[:MAX_PATH_CHARS]
        stage = item.stage if item.complete else f"{item.stage}, partial"
        lines.append(
            f"[{handle}] {stage} · {status} · {candidate.artist} — {candidate.title} · {detail}"
        )
    return "\n".join(lines)
