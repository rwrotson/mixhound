from collections import Counter
from collections.abc import Mapping, Sequence
from typing import TypedDict

from mixhound.models.domain import DiscoverySource, DiscoveryTrack
from mixhound.services.identity import WantedRecording, contains_words, version_tokens
from mixhound.services.pages import page_text_matches
from mixhound.services.reading import MAX_QUOTE, PageText


class ExcerptCheck(TypedDict):
    """A source claim and the outcome of checking its quoted text."""

    claim: str
    url: str
    final_url: str | None
    excerpt: str
    status: str


class TrackExcerptChecks(TypedDict):
    """The recording and its cited excerpts for manual review."""

    candidate_id: str
    artist: str
    title: str
    version: str | None
    sources: list[ExcerptCheck]


class SonicExcerptReport(TypedDict):
    """Quote coverage among published verified tracks."""

    verified_tracks: int
    matched_tracks: int
    skips: dict[str, int]
    tracks: list[TrackExcerptChecks]


def _excerpt_status(
    source: DiscoverySource, excerpt: str, page: PageText | None, wanted: WantedRecording
) -> str:
    if len(excerpt) > MAX_QUOTE:
        return "excerpt_too_long"
    if not source.claim.strip():
        return "missing_claim"
    if page is None:
        return "page_not_opened"

    matching = [
        part
        for part in (*page.header, *page.body.split("\n\n"))
        if contains_words(" ".join(part.split()), excerpt)
    ]
    if not matching:
        return "excerpt_not_found"

    track_page = source.target_type == "track" and any(
        line.startswith("Title: ") and page_text_matches(line, wanted, exact_version=True)
        for line in page.header
    )
    versions = version_tokens(wanted.title, wanted.version)
    for part in matching:
        if page_text_matches(part, wanted, exact_version=True) or (
            track_page and version_tokens(part) <= versions
        ):
            return "matched"
    return "recording_scope_unconfirmed"


def sonic_excerpt_report(
    tracks: Sequence[DiscoveryTrack], pages: Mapping[str, tuple[str, PageText]]
) -> SonicExcerptReport:
    """Check quoted text and recording scope using only pages observed in this run."""
    by_url = {final: (final, page) for final, page in pages.values()} | dict(pages)
    checked: list[TrackExcerptChecks] = []
    skips: Counter[str] = Counter()
    matched_tracks = 0
    for track in tracks:
        wanted = WantedRecording(
            track.artist, track.title, track.version_qualifier, (track.artist_alt, track.title_alt)
        )
        sources: list[ExcerptCheck] = []
        for source in track.sources:
            excerpt = " ".join((source.sonic_excerpt or "").split())
            if not excerpt:
                continue
            final, page = by_url.get(source.url, (None, None))
            status = _excerpt_status(source, excerpt, page, wanted)
            sources.append(
                ExcerptCheck(
                    claim=source.claim,
                    url=source.url,
                    final_url=final,
                    excerpt=excerpt[:MAX_QUOTE],
                    status=status,
                )
            )
            if status != "matched":
                skips[status] += 1
        if not sources:
            skips["missing_excerpt"] += 1
        matched_tracks += any(source["status"] == "matched" for source in sources)
        checked.append(
            TrackExcerptChecks(
                candidate_id=str(track.id),
                artist=track.artist,
                title=track.title,
                version=track.version_qualifier,
                sources=sources,
            )
        )
    return SonicExcerptReport(
        verified_tracks=len(tracks),
        matched_tracks=matched_tracks,
        skips=dict(skips),
        tracks=checked,
    )
