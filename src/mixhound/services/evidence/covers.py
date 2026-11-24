import unicodedata

from mixhound.models.domain import DiscoveryTrack
from mixhound.models.research import CoverQuote
from mixhound.services.identity import fold, recording_title_and_version, version_tokens
from mixhound.services.ports import CatalogRecording
from mixhound.services.reading import PageText

COVER_QUOTE_LIMIT = 500


def needs_cover_evidence(track: DiscoveryTrack) -> bool:
    """Whether the candidate claims to be a cover."""
    return (
        "cover" in version_tokens(track.version_qualifier)
        or recording_title_and_version(track.title, None)[0] != track.title
        or bool(track.original_artist or track.original_title)
    )


def catalog_cover_url(track: DiscoveryTrack, recording: CatalogRecording | None) -> str | None:
    """Find a sourced link from this recording to the claimed original."""
    if recording is None or recording.entity_facts is None:
        return None
    if not track.original_artist or not track.original_title:
        return None
    for relation in recording.entity_facts.relations:
        if (
            relation.kind != "cover_of"
            or relation.scope != "recording"
            or fold(relation.target.name) != fold(track.original_title)
        ):
            continue
        if not relation.target.artist or fold(relation.target.artist) != fold(
            track.original_artist
        ):
            continue
        for source in relation.sources:
            if source.name in {"musicbrainz", "secondhandsongs"} and source.url:
                return source.url
    return None


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def cover_quote(
    track: DiscoveryTrack, source_url: str, quote: str, page: PageText
) -> CoverQuote | None:
    """Return a quote only when it occurs in the source text."""
    excerpt = _normalized(quote)
    if (
        not track.original_artist
        or not track.original_title
        or not 0 < len(excerpt) <= COVER_QUOTE_LIMIT
        or not any(
            excerpt in _normalized(part) for part in (*page.header, *page.body.split("\n\n"))
        )
    ):
        return None
    return CoverQuote(
        candidate_id=track.id,
        artist=track.artist[:200],
        title=track.title[:200],
        original_artist=track.original_artist[:200],
        original_title=track.original_title[:200],
        quote=excerpt,
        source_url=source_url,
        page_title=next((line[:200] for line in page.header if line.startswith("Title: ")), None),
    )
