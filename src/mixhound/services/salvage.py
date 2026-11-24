"""What a run cut off before any candidate note can still offer, and how it says why it stopped."""

from collections.abc import Sequence
from dataclasses import dataclass

from mixhound.models.domain import SonicProfile
from mixhound.models.research import ResearchCandidate, ResearchOutput, ResearchPath, ResearchSource
from mixhound.services.identity import recording_key

# Why a research stopped, by failure code, as the run's failure message says it.
STOP_REASONS = {
    "timeout": "the research ran out of time",
    "request_timeout": "the model stopped responding",
    "budget_exceeded": "the cost limit was reached",
    "limit_reached": "a usage or request limit was reached",
    "output_limit": "the model's answer hit its output limit",
    "invalid_result": "the model returned an answer that could not be used",
    "auth_unavailable": "the model provider refused the credentials",
    "model_unavailable": "the model is not available",
    "search_unavailable": "web search failed",
    "process_failure": "the research failed unexpectedly",
}
NOTES_SOURCE = "the research's interim notes"
SALVAGE_SOURCE = "recordings the research looked up and catalog leads, none of them researched"


def stop_reason(code: str) -> str:
    """The failure message's wording of a failure code."""
    return STOP_REASONS.get(code, code.replace("_", " "))


def partial_message(code: str, source: str) -> str:
    """The failure message of a run whose results stand in for a research that stopped early."""
    return f"Research stopped early: {stop_reason(code)}. Partial results from {source}."


@dataclass(frozen=True)
class _Lead:
    """A recording to offer unresearched, with whatever the catalog pool said about it."""

    artist: str
    title: str
    version: str | None = None
    reference_id: str | None = None
    via: str | None = None
    url: str | None = None


def _candidate(lead: _Lead, reason: str) -> ResearchCandidate:
    return ResearchCandidate(
        artist=lead.artist,
        title=lead.title,
        artist_alt=None,
        title_alt=None,
        album=None,
        year=None,
        version_qualifier=lead.version,
        original_artist=None,
        original_title=None,
        genres=[],
        similarity_score=None,
        confidence="low",
        researched=False,
        similarities=[],
        differences=[f"Not researched: {reason}"],
        closest_reference_ids=[lead.reference_id] if lead.reference_id else [],
        discovery_paths=[
            ResearchPath(strategy="catalog", explanation=lead.via, source_url=lead.url)
        ]
        if lead.via
        else [],
        sources=[
            ResearchSource(url=lead.url, claim=lead.via or "Catalog lead", target_type="other")
        ]
        if lead.url
        else [],
        listening_urls=[],
    )


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def salvaged_output(
    code: str,
    described: Sequence[tuple[str, str, str | None]],
    pool: Sequence[dict[str, object]],
    profile: SonicProfile | None = None,
) -> ResearchOutput | None:
    """Unresearched candidates: the recordings the research looked up, then the catalog pool.

    None when there is neither; the usual screening, verification and trimming follow.
    """
    reason = f"research stopped early ({stop_reason(code)})"
    seen: set[str] = set()
    candidates: list[ResearchCandidate] = []

    def add(item: ResearchCandidate) -> None:
        key = recording_key(item.artist, item.title, qualifier=item.version_qualifier)
        if key not in seen:
            seen.add(key)
            candidates.append(item)

    for artist, title, version in described:
        add(_candidate(_Lead(artist, title, version), f"{reason}; the research had looked it up"))
    for item in pool:
        name, track, url = _text(item.get("artist")), _text(item.get("title")), item.get("url")
        if name is None or track is None:
            continue
        lead = _Lead(
            name,
            track,
            version=_text(item.get("version")),
            reference_id=_text(item.get("reference_id")),
            via=_text(item.get("via")),
            url=url if isinstance(url, str) and url.startswith("http") else None,
        )
        add(_candidate(lead, f"{reason}; a catalog lead"))
    if not candidates:
        return None
    return ResearchOutput(sonic_profile=profile or SonicProfile(), candidates=candidates)
