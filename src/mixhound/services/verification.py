import logging
from collections.abc import Iterable
from dataclasses import replace
from urllib.parse import urlsplit

from pydantic import TypeAdapter, ValidationError

from mixhound.models.domain import (
    DiscoveryListeningLink,
    DiscoveryResearchResult,
    DiscoverySource,
    DiscoveryTrack,
)
from mixhound.models.research import CoverQuote
from mixhound.services.cache import (
    DAY,
    CacheSpace,
    cached_value,
    fingerprint,
    remember,
    typed_codec,
)
from mixhound.services.evidence.covers import COVER_QUOTE_LIMIT, cover_quote, needs_cover_evidence
from mixhound.services.evidence.credits import credit_names
from mixhound.services.evidence.verdicts import MIN_VERIFIED_SCORE
from mixhound.services.exclusions import metadata_key
from mixhound.services.identity import (
    contains_words,
    fold,
    identity_matches,
    recording_key,
    recording_title_and_version,
    version_tokens,
)
from mixhound.services.links import choose_preferred
from mixhound.services.listening import (
    missing_links,
    seed_url,
    service_name,
    supported_link,
    wanted,
)
from mixhound.services.pages import GONE_STATUSES, PageInspector, page_text_matches
from mixhound.services.ports import (
    Cache,
    CatalogRecording,
    CatalogUnavailableError,
    FetchError,
    TrackCatalog,
)
from mixhound.services.reading import PageText, read_page
from mixhound.services.run_state import RunState, alternates, bounded
from mixhound.services.run_trace import observe
from mixhound.services.urls import host_matches

log = logging.getLogger(__name__)

MAX_SOURCES_CHECKED = 6
MAX_LINKS_CHECKED = 8
PAGE_MATCHES = CacheSpace("page-match", 14 * DAY)
COVER_PAGE_MATCHES = CacheSpace("cover-page-match-v1", 14 * DAY, private=True)
PRIVATE_PAGE_MATCHES = CacheSpace("page-match-v2", 14 * DAY, private=True)
VERIFIED_LINKS = CacheSpace("verified-listening-links-v1", None)
_LINKS = typed_codec(TypeAdapter(list[DiscoveryListeningLink]), keep=bool)
# Sources checked first: the most specific pages name the recording most reliably.
_SOURCE_ORDER = {"track": 0, "album": 1, "review": 2, "other": 3, "artist": 4}


def likely_result(state: RunState, track: DiscoveryTrack) -> bool:
    """A confirmed candidate with a reasoned similarity high enough to be published."""
    return (
        track.id in state.confirmed
        and bool(track.similarities)
        and (track.similarity_score or 0) >= MIN_VERIFIED_SCORE
    )


def _link_key(track: DiscoveryTrack) -> str:
    key = fingerprint(metadata_key(track), track.artist_alt, track.title_alt, track.isrc)
    return fingerprint(key, "cover-identity-v1") if needs_cover_evidence(track) else key


def _page_address(url: str, track: DiscoveryTrack) -> tuple[CacheSpace, str]:
    parts = urlsplit(url)
    space = PRIVATE_PAGE_MATCHES if parts.query or parts.username else PAGE_MATCHES
    if needs_cover_evidence(track):
        space = COVER_PAGE_MATCHES
    return space, fingerprint(
        url, track.artist, track.title, track.version_qualifier, alternates(track)
    )


def _public_link(link: DiscoveryListeningLink) -> bool:
    url = urlsplit(link.url)
    query = url.query
    return (
        not url.username
        and not url.fragment
        and (
            not query
            or (url.hostname == "www.youtube.com" and query.startswith("v=") and "&" not in query)
        )
        and supported_link(link.url, link.service, link.target_type)
    )


def promote_album_sources(result: DiscoveryResearchResult) -> None:
    """Offer a confirmed Bandcamp album page as a listening link; playback picks the track."""
    for track in result.results + result.unverified_leads:
        known = {link.url for link in track.listening_links}
        for source in track.sources:
            host = (urlsplit(source.url).hostname or "").lower()
            if (
                source.target_type == "album"
                and source.reachable is True
                and source.matches_recording is True
                and source.url not in known
                and urlsplit(source.url).scheme == "https"
                and host_matches(host, "bandcamp.com")
                and urlsplit(source.url).path.startswith("/album/")
            ):
                track.listening_links.append(
                    DiscoveryListeningLink(
                        url=source.url,
                        service="bandcamp",
                        target_type="album",
                        reachable=True,
                    ),
                )
                known.add(source.url)


def _add_catalog_recording(
    state: RunState, track: DiscoveryTrack, recording: CatalogRecording
) -> None:
    """Fill identifiers and add the catalog's pages and playable links of a confirmed match."""
    if recording.mbid:
        track.external_recording_id = track.external_recording_id or f"mbid:{recording.mbid}"
    if track.year is None:
        track.year = recording.year
    if recording.isrcs and not track.isrc:
        track.isrc = recording.isrcs[0]
    _add_catalog_pages(state, track, recording)
    _add_catalog_links(state, track, recording)


def _add_catalog_pages(state: RunState, track: DiscoveryTrack, recording: CatalogRecording) -> None:
    for page in recording.pages:
        if all(source.url != page.url for source in track.sources):
            track.sources.append(
                DiscoverySource(
                    url=page.url,
                    source_type=page.source,
                    target_type="track",
                    claim=f"{page.source} catalog: {recording.artist} — {recording.title}",
                    reachable=True,
                    matches_recording=True,
                ),
            )
        state.trust(track, page.url)


def _add_catalog_links(state: RunState, track: DiscoveryTrack, recording: CatalogRecording) -> None:
    """Add the catalog's track pages on services the consumer can play."""
    for link in recording.links:
        service = service_name(link.url)
        if service is None or not supported_link(link.url, service, link.target):
            continue
        if all(known.url != link.url for known in track.listening_links):
            track.listening_links.append(
                DiscoveryListeningLink(
                    url=link.url, service=service, target_type="track", reachable=True
                ),
            )
        state.trust(track, link.url)


def _exact_catalog_match(track: DiscoveryTrack, recording: CatalogRecording) -> bool:
    _, version = recording_title_and_version(track.title, track.version_qualifier)
    identity = wanted(track)
    if version and not contains_words(fold(recording.title), fold(version)):
        return False
    if identity_matches(recording.artist, recording.title, identity):
        return True
    if version is None:
        return False
    base = fold(recording.title).removesuffix(f" {fold(version)}")
    return identity_matches(recording.artist, base, replace(identity, version=None))


def _add_deep_credits(track: DiscoveryTrack, recording: CatalogRecording) -> None:
    track.artist_ids = list(recording.artist_mbids)
    track.artist_credits = sorted(credit_names(recording.artist))
    facts = recording.entity_facts
    if facts is None:
        return
    performers = [
        relation.target
        for relation in facts.relations
        if relation.kind in {"performer", "artist", "credited_artist"}
        and relation.scope == "recording"
        and relation.sources
        and relation.target.kind == "artist"
    ]
    track.artist_credits.extend(entity.name for entity in performers)
    track.artist_ids = list(
        dict.fromkeys(
            (
                *track.artist_ids,
                *(
                    item.value
                    for entity in performers
                    for item in entity.ids
                    if item.namespace == "musicbrainz_artist"
                ),
            )
        )
    )
    originals = {
        (relation.target.artist, relation.target.name)
        for relation in facts.relations
        if relation.kind == "cover_of"
        and relation.scope == "recording"
        and relation.target.artist
        and any(
            source.name in {"musicbrainz", "secondhandsongs"} and source.url
            for source in relation.sources
        )
    }
    if len(originals) == 1:
        original_artist, original_title = next(iter(originals))
        track.original_artist = original_artist
        track.original_title = original_title


def _recording_passages(track: DiscoveryTrack, page: PageText, *, title_scope: bool) -> list[str]:
    identity = wanted(track)
    # Cover describes the relationship to a composition and can appear on the page
    # even when the exact recording is credited without a cover marker.
    identity = replace(identity, version=f"{identity.version or ''} cover".strip())
    title_match = title_scope and any(
        line.startswith("Title: ") and page_text_matches(line, identity, exact_version=True)
        for line in page.header
    )
    markers = version_tokens(*recording_title_and_version(track.title, track.version_qualifier))
    return [
        part
        for part in (*page.header, *page.body.split("\n\n"))
        if part
        and (
            page_text_matches(part, identity, exact_version=True)
            or (
                title_match
                and part.startswith(("Description: ", "description: "))
                and version_tokens(part) - {"cover"} <= markers
            )
        )
    ]


class ResultVerifier:
    """Server-side confirmation of results: catalogs, source pages and listening links."""

    def __init__(self, catalog: TrackCatalog, pages: PageInspector | None, cache: Cache) -> None:
        self.catalog = catalog
        self.pages = pages
        self.cache = cache

    # Catalog confirmation -------------------------------------------------------------

    async def confirm_catalog(self, state: RunState, result: DiscoveryResearchResult) -> None:
        """Confirm identities through one catalog request per result; fill year and ISRC."""

        async def confirm(track: DiscoveryTrack) -> None:
            state.check()
            key = "|".join(
                (
                    recording_key(track.artist, track.title, qualifier=track.version_qualifier),
                    track.isrc or "",
                ),
            )
            if key in state.catalog_answers:
                found = state.catalog_answers[key]
            elif state.catalog_down:
                return
            else:
                try:
                    found = await self.catalog.candidate(
                        track.artist, track.title, version=track.version_qualifier, isrc=track.isrc
                    )
                except CatalogUnavailableError as error:
                    log.warning("catalog_unavailable error=%s", error)
                    state.catalog_down = True
                    return
                state.catalog_answers[key] = found
            observe("candidate.catalog", candidate=track.id, key=key, recording=found)
            if found is not None:
                self._accept_recording(state, track, found)

        await bounded(result.results + result.unverified_leads, confirm)

    @staticmethod
    def _accept_recording(
        state: RunState, track: DiscoveryTrack, recording: CatalogRecording
    ) -> None:
        deep = state.deadline is not None
        if deep and not _exact_catalog_match(track, recording):
            return
        state.recordings[track.id] = recording
        if not recording.confirmed:
            return
        _add_catalog_recording(state, track, recording)
        if deep:
            _add_deep_credits(track, recording)

    async def resolve_links(
        self, state: RunState, tracks: list[DiscoveryTrack]
    ) -> list[DiscoveryTrack]:
        """Add service links found from each result's streaming page; return those still short."""

        async def resolve(track: DiscoveryTrack) -> None:
            state.check()
            seed = seed_url(track)
            known = state.recordings.get(track.id)
            if seed is None or (known and any(link.url == seed for link in known.links)):
                return  # The catalog lookup already started from this page.
            key = f"url:{seed}"
            if key in state.catalog_answers:
                found = state.catalog_answers[key]
            elif state.catalog_down:
                return
            else:
                try:
                    found = await self.catalog.links(seed)
                except CatalogUnavailableError as error:
                    log.warning("catalog_unavailable error=%s", error)
                    state.catalog_down = True
                    return
                state.catalog_answers[key] = found
            if found is not None and identity_matches(found.artist, found.title, wanted(track)):
                _add_catalog_links(state, track, found)

        await bounded(tracks, resolve)
        still = {track.id for track in missing_links(DiscoveryResearchResult(results=tracks))}
        return [track for track in tracks if track.id in still]

    # Independent page checks ----------------------------------------------------------

    async def confirm_sources(self, state: RunState, result: DiscoveryResearchResult) -> None:
        """Fetch the research's own sources and keep only what the pages show."""

        async def confirm(track: DiscoveryTrack) -> None:
            if track.id in state.confirmed:
                return  # A catalog already confirmed it; the sources stay as claims.
            pending = sorted(
                track.sources, key=lambda source: _SOURCE_ORDER.get(source.target_type, 5)
            )
            for source in pending[:MAX_SOURCES_CHECKED]:
                state.check()
                matches = await self.page_matches(source.url, track)
                if matches is None:
                    continue
                source.reachable, source.matches_recording = True, matches
                if matches:
                    state.trust(track, source.url)
                    break

        await bounded(result.results + result.unverified_leads, confirm)

    async def scoped_excerpts(self, state: RunState, track: DiscoveryTrack) -> list[str]:
        """Read source passages attributable to the candidate's exact recording."""
        excerpts: list[str] = []
        for source in sorted(track.sources, key=lambda item: _SOURCE_ORDER[item.target_type])[
            :MAX_SOURCES_CHECKED
        ]:
            state.check()
            if source.target_type == "artist":
                continue
            entry = state.pages.get(source.url)
            if entry is None and self.pages is not None:
                try:
                    entry = await read_page(self.pages.fetch, source.url, self.cache)
                except FetchError, OSError, ValueError:
                    continue
                state.pages[source.url] = entry
            if entry is None:
                continue
            parts = _recording_passages(track, entry[1], title_scope=source.target_type == "track")
            if parts:
                source.reachable = source.matches_recording = True
                state.trust(track, entry[0])
                excerpts.extend(parts)
        return excerpts

    async def cover_excerpt(self, state: RunState, track: DiscoveryTrack) -> CoverQuote | None:
        """Find one cited cover excerpt in the observed or freshly fetched source."""
        for source in track.sources[:MAX_SOURCES_CHECKED]:
            quote = (source.cover_quote or "").strip()
            if not quote or len(quote) > COVER_QUOTE_LIMIT:
                continue
            state.check()
            entry = state.pages.get(source.url)
            if entry is None and self.pages is not None:
                try:
                    entry = await read_page(self.pages.fetch, source.url, self.cache)
                except FetchError, OSError, ValueError:
                    continue
            if (
                entry is not None
                and (checked := cover_quote(track, entry[0], quote, entry[1]))
                and (
                    state.deadline is None
                    or any(
                        contains_words(fold(part), fold(quote))
                        for part in _recording_passages(
                            track, entry[1], title_scope=source.target_type == "track"
                        )
                    )
                )
            ):
                return checked
        return None

    async def page_matches(self, url: str, track: DiscoveryTrack) -> bool | None:
        """Whether the page names this recording; None when it could not be fetched."""
        match = await self._page_observation(url, track)
        return match if isinstance(match, bool) else None

    async def _page_observation(self, url: str, track: DiscoveryTrack) -> bool | str | None:
        pages = self.pages
        if pages is None:
            return None

        async def compute() -> bool | str | None:
            try:
                return await pages.verify_recording(
                    url,
                    track.artist,
                    track.title,
                    track.version_qualifier,
                    alternates=alternates(track),
                )
            except FetchError as error:
                return "gone" if error.status in GONE_STATUSES else None
            except OSError, ValueError:
                return None

        space, key = _page_address(url, track)
        match = await remember(self.cache, space, key, compute)
        observe("candidate.page", candidate=track.id, url=url, match=match)
        return match

    # Listening links ------------------------------------------------------------------

    async def _link_disproved(self, url: str, track: DiscoveryTrack) -> bool:
        cached = await cached_value(self.cache, *_page_address(url, track))
        return cached == "gone" or cached is False

    async def discard_disproved_links(
        self, state: RunState, result: DiscoveryResearchResult
    ) -> None:
        """Stop a stale catalog listing from restoring a disproved listening link."""
        if state.research_context_id is None:
            return

        async def discard(track: DiscoveryTrack) -> None:
            for link in track.listening_links[:MAX_LINKS_CHECKED]:
                state.check()
                if await self._link_disproved(link.url, track):
                    link.reachable = False

        await bounded(result.results + result.unverified_leads, discard)

    async def reuse_links(self, state: RunState, tracks: list[DiscoveryTrack]) -> None:
        """Restore publicly verified links before asking the link-finding model."""
        if state.research_context_id is None or state.run.input.refresh:
            return

        async def restore(track: DiscoveryTrack) -> None:
            async def absent() -> list[DiscoveryListeningLink]:
                return []

            links = await remember(self.cache, VERIFIED_LINKS, _link_key(track), absent, _LINKS)
            offered = {link.url: link for link in track.listening_links}
            for link in links:
                if await self._link_disproved(link.url, track):
                    continue
                if link.url not in offered:
                    track.listening_links.append(link.model_copy(deep=True))
                else:
                    offered[link.url].reachable = True
                state.trust(track, link.url)

        await bounded(tracks, restore)

    async def _store_links(self, track: DiscoveryTrack) -> None:
        changes = {
            link.url: link
            for link in track.listening_links
            if link.reachable is not None and _public_link(link)
        }
        if not changes:
            return
        key = _link_key(track)
        found, raw = await self.cache.get(VERIFIED_LINKS.storage_namespace, key)
        try:
            old = _LINKS.decode(raw) if found else []
        except ValidationError:
            old = []
        current = [link for url, link in changes.items() if link.reachable is True]
        current += [link for link in old if link.url not in changes]
        await self.cache.set(
            VERIFIED_LINKS.storage_namespace,
            key,
            _LINKS.encode(current[:MAX_LINKS_CHECKED]),
            VERIFIED_LINKS.ttl,
        )

    async def confirm_links(self, state: RunState, result: DiscoveryResearchResult) -> None:
        """Check each result's listening links, then pick its preferred link.

        Playback is not checked here: the consumer of the results does that.
        """

        async def confirm(track: DiscoveryTrack) -> None:
            known = state.trusted_urls.get(track.id, set())
            for link in track.listening_links[:MAX_LINKS_CHECKED]:
                state.check()
                if link.url in known and not state.run.input.refresh:
                    link.reachable = True if link.reachable is None else link.reachable
                else:
                    await self._check_link(link, track, refresh=state.run.input.refresh)
                    if link.reachable is True and link.target_type == "track":
                        state.trust(track, link.url)
            choose_preferred(track)
            observe("candidate.links", candidate=track.id, links=track.listening_links)
            if state.research_context_id is not None:
                await self._store_links(track)

        await bounded(result.results + result.unverified_leads, confirm)

    async def _check_link(
        self, link: DiscoveryListeningLink, track: DiscoveryTrack, *, refresh: bool
    ) -> None:
        """Mark a vanished page unreachable, a matching one reachable, and others unknown."""
        if link.target_type == "album":
            # An album page lists the track among others; only its existence is checked.
            gone = self.pages is not None and await self.pages.gone(link.url)
            link.reachable = False if gone else link.reachable
            return
        match = await self._page_observation(link.url, track)
        if match == "gone" or (match is False and refresh):
            link.reachable = False
        else:
            link.reachable = True if match is True else None

    async def verify_proposed(
        self,
        state: RunState,
        proposals: Iterable[tuple[DiscoveryTrack, DiscoveryListeningLink]],
    ) -> None:
        """Add proposed track pages whose content names the recording."""

        async def verify(item: tuple[DiscoveryTrack, DiscoveryListeningLink]) -> None:
            track, link = item
            if await self.page_matches(link.url, track):
                link.reachable = True
                if all(other.url != link.url for other in track.listening_links):
                    track.listening_links.append(link)
                state.trust(track, link.url)

        await bounded(proposals, verify)
