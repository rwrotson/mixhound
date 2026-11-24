from collections.abc import Sequence
from dataclasses import dataclass

from mixhound.models.domain import SonicProfile
from mixhound.models.research import ResearchCandidate, ResearchOutput, ResearchSummary
from mixhound.services.evidence.links import _split_alternate
from mixhound.services.identity import recording_key
from mixhound.services.run_trace import observe


def candidate_key(candidate: ResearchCandidate) -> str:
    """The recording key of a candidate, the same for its noted and its merged form."""
    artist, _ = _split_alternate(candidate.artist, candidate.artist_alt)
    title, _ = _split_alternate(candidate.title, candidate.title_alt)
    return recording_key(artist, title, qualifier=candidate.version_qualifier)


@dataclass(frozen=True)
class NotedOutput:
    """A research's assembled answer and the changes that named no note."""

    output: ResearchOutput
    unknown_changes: int = 0


def noted_output(
    notes: Sequence[ResearchCandidate], summary: ResearchSummary | None = None
) -> NotedOutput:
    """The candidates of a research's notes, corrected by its summary, best first.

    Notes are numbered from 1 in the order they were recorded. Researched candidates come
    before unresearched ones; within each, the higher score first.
    """
    candidates: dict[int, ResearchCandidate] = {
        number: note.model_copy(deep=True) for number, note in enumerate(notes, 1)
    }
    unknown = 0
    for change in summary.changes if summary else []:
        candidate = candidates.get(change.note)
        if candidate is None:
            unknown += 1
        elif change.drop:
            del candidates[change.note]
        else:
            if change.similarity_score is not None:
                candidate.similarity_score = change.similarity_score
            if change.confidence is not None:
                candidate.confidence = change.confidence
    ordered = sorted(
        candidates.values(),
        key=lambda candidate: (not candidate.researched, -(candidate.similarity_score or 0)),
    )
    profile = summary.sonic_profile if summary else SonicProfile()
    return NotedOutput(ResearchOutput(sonic_profile=profile, candidates=ordered), unknown)


def _absorb(kept: ResearchCandidate, other: ResearchCandidate) -> ResearchCandidate:
    """Keep the higher-scored candidate and add the other's paths, sources, and links."""
    if (other.similarity_score or -1) > (kept.similarity_score or -1):
        kept, other = other.model_copy(deep=True), kept
    paths = {
        (path.strategy, path.explanation, path.source_url if path.strategy == "web" else None)
        for path in kept.discovery_paths
    }
    kept.discovery_paths += [
        path
        for path in other.discovery_paths
        if (path.strategy, path.explanation, path.source_url if path.strategy == "web" else None)
        not in paths
    ]
    urls = {source.url for source in kept.sources}
    excerpts = {
        (source.url, source.claim, source.target_type): source.sonic_excerpt
        for source in other.sources
        if source.sonic_excerpt
    }
    for index, source in enumerate(kept.sources):
        excerpt = excerpts.get((source.url, source.claim, source.target_type))
        if excerpt and not source.sonic_excerpt:
            kept.sources[index] = source.model_copy(update={"sonic_excerpt": excerpt})
    quotes = {source.url: source.cover_quote for source in other.sources if source.cover_quote}
    for index, source in enumerate(kept.sources):
        quote = quotes.get(source.url)
        if quote and not source.cover_quote:
            kept.sources[index] = source.model_copy(update={"cover_quote": quote})
    kept.sources += [source for source in other.sources if source.url not in urls]
    kept.listening_urls = list(dict.fromkeys(kept.listening_urls + other.listening_urls))
    kept.researched = kept.researched or other.researched
    return kept


def merge_outputs(
    outputs: dict[str, ResearchOutput],
) -> tuple[ResearchOutput, int]:
    """Combine the orchestrator and delegated answers; return the merged answer and the overlap.

    Candidates are interleaved best-first across strategies; one recording found by several
    strategies becomes one candidate. The overlap counts recordings found by two or more.
    """
    merged: dict[str, ResearchCandidate] = {}
    finders: dict[str, set[str]] = {}
    queues = [(name, list(output.candidates)) for name, output in outputs.items()]
    for rank in range(max((len(queue) for _, queue in queues), default=0)):
        for name, queue in queues:
            if rank >= len(queue):
                continue
            candidate = queue[rank]
            key = candidate_key(candidate)
            if key in merged:
                observe(
                    "candidate.merge",
                    key=key,
                    strategy=name,
                    existing=merged[key],
                    incoming=candidate,
                )
            finders.setdefault(key, set()).add(name)
            merged[key] = (
                _absorb(merged[key], candidate)
                if key in merged
                else candidate.model_copy(deep=True)
            )
    profile = next(
        (
            output.sonic_profile
            for output in outputs.values()
            if output.sonic_profile.summary or output.sonic_profile.shared_traits
        ),
        SonicProfile(),
    )
    overlap = sum(len(names) > 1 for names in finders.values())
    return ResearchOutput(sonic_profile=profile, candidates=list(merged.values())), overlap
