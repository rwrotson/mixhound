from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

import structlog
from deadwax import (
    AlbumQuery,
    ArtistIdentity,
    ArtistQuery,
    Capability,
    CatalogExpansion,
    Deadwax,
    DeadwaxError,
    Dossier,
    Entity,
    EntityKind,
    EntityType,
    ErrorKind,
    IdKind,
    InvalidQueryError,
    LabelQuery,
    LookupConfig,
    MetricKind,
    Provenance,
    Query,
    RecordIdentity,
    Relation,
    RelationKind,
    RelationLimit,
    ReleaseTrack,
    Request,
    TrackQuery,
    UnresolvedQuery,
    VersionKind,
    WorkPerformance,
)
from pydantic import TypeAdapter

from mixhound.config import DeadwaxSettings
from mixhound.services.cache import CacheSpace, fingerprint, refreshing, remember, typed_codec
from mixhound.services.identity import normalize, recording_title_and_version
from mixhound.services.ports import (
    CATALOG_SOURCES,
    Cache,
    CatalogAttribute,
    CatalogCredit,
    CatalogEntity,
    CatalogEntityFacts,
    CatalogEntityType,
    CatalogId,
    CatalogLead,
    CatalogLink,
    CatalogListeners,
    CatalogPage,
    CatalogProfile,
    CatalogRecording,
    CatalogRelation,
    CatalogSimilarity,
    CatalogSource,
    CatalogTag,
    CatalogText,
    CatalogUnavailableError,
    DossierFact,
    LeadGroup,
    Preview,
)

log = structlog.get_logger(__name__)
DOSSIER = typed_codec(TypeAdapter(Dossier), keep=lambda value: not value.errors)

# Sources of preview clips, in the order audio analysis tries them.
PREVIEW_ORDER = ("itunes", "spotify", "bandcamp")
TAGS_PER_SOURCE = 8
TEXT_EXCERPT = 600
# The identity pass failing for these reasons means the catalog is down, not the recording unknown.
UNAVAILABLE = frozenset(
    {ErrorKind.FAILED, ErrorKind.TIMEOUT, ErrorKind.BLOCKED, ErrorKind.RATE_LIMITED}
)

# Keep the original selection for unconfigured installations across deadwax upgrades.
DEFAULT_SOURCES = (
    "musicbrainz",
    "itunes",
    "odesli",
    "bandcamp",
    "wikipedia",
    "lastfm",
    "discogs",
    "listenbrainz",
    "secondhandsongs",
    "kexp",
    "spotify",
    "youtube",
    "genius",
)

ENTITY_FACETS = frozenset(
    {
        Capability.IDENTITY,
        Capability.TAGS,
        Capability.RELATIONS,
        Capability.CREDITS,
        Capability.METRICS,
        Capability.TEXTS,
    }
)
REFERENCE_FACETS = ENTITY_FACETS | {Capability.PREVIEWS}
CANDIDATE_FACETS = frozenset(
    {
        Capability.IDENTITY,
        Capability.LINKS,
        Capability.PREVIEWS,
        Capability.TAGS,
        Capability.CREDITS,
        Capability.TEXTS,
        Capability.RELATIONS,
    }
)
# Relations that describe a candidate; similarity relations would only add lookups.
CANDIDATE_RELATIONS = tuple(
    RelationLimit(kind=kind, per_source=limit)
    for kind, limit in (
        (RelationKind.LABEL, 3),
        (RelationKind.APPEARS_ON, 3),
        (RelationKind.MEMBER, 6),
        (RelationKind.PROJECT, 6),
        (RelationKind.REMIX_OF, 3),
        (RelationKind.COVER_OF, 3),
        (RelationKind.SAMPLES, 5),
    )
)
RECORD_RELATIONS = (
    *CANDIDATE_RELATIONS,
    RelationLimit(kind=RelationKind.REMIXED_BY, target=EntityType.RECORDING, per_source=3),
    RelationLimit(kind=RelationKind.COVERED_BY, target=EntityType.RECORDING, per_source=3),
    RelationLimit(kind=RelationKind.SAMPLED_BY, target=EntityType.RECORDING, per_source=5),
    RelationLimit(kind=RelationKind.COMPILATION, target=EntityType.RELEASE, per_source=3),
    RelationLimit(kind=RelationKind.ASSOCIATED, target=EntityType.ARTIST, per_source=6),
)
REFERENCE_RELATIONS = (
    *RECORD_RELATIONS,
    RelationLimit(kind=RelationKind.SIMILAR, target=EntityType.RECORDING, per_source=15),
    RelationLimit(kind=RelationKind.SIMILAR, target=EntityType.ARTIST, per_source=8),
    RelationLimit(kind=RelationKind.SIMILAR_ARTIST_RECORDING, per_source=16),
)
DEEP_RELATIONS = tuple(
    RelationLimit(kind=kind, per_source=limit)
    for kind, limit in (
        (RelationKind.BROADCAST, 6),
        (RelationKind.MIX, 6),
        (RelationKind.CO_PLAYED, 16),
        (RelationKind.COMPILATION, 8),
        (RelationKind.ALIAS, 8),
        (RelationKind.COVERED_BY, 3),
    )
)


def _deep_relations(base: tuple[RelationLimit, ...], *, covers: bool) -> tuple[RelationLimit, ...]:
    kinds = {item.kind for item in DEEP_RELATIONS}
    return (
        *(item for item in base if item.kind not in kinds),
        *(
            RelationLimit(kind=item.kind, per_source=15)
            if covers and item.kind is RelationKind.COVERED_BY
            else item
            for item in DEEP_RELATIONS
        ),
    )


ARTIST_RELATIONS = (
    RelationLimit(kind=RelationKind.SIMILAR, target=EntityType.ARTIST, per_source=8),
    RelationLimit(kind=RelationKind.MEMBER, target=EntityType.ARTIST, per_source=6),
    RelationLimit(kind=RelationKind.PROJECT, target=EntityType.ARTIST, per_source=6),
    RelationLimit(kind=RelationKind.ASSOCIATED, target=EntityType.ARTIST, per_source=6),
    RelationLimit(kind=RelationKind.RELEASE, target=EntityType.RELEASE, per_source=8),
    RelationLimit(kind=RelationKind.LABEL, target=EntityType.LABEL, per_source=3),
)
LABEL_RELATIONS = (
    RelationLimit(kind=RelationKind.PARENT_LABEL, target=EntityType.LABEL, per_source=3),
    RelationLimit(kind=RelationKind.SUBLABEL, target=EntityType.LABEL, per_source=8),
    RelationLimit(kind=RelationKind.LABEL_RELEASE, target=EntityType.RELEASE, per_source=8),
)
EXPLORATION_RELATIONS = {
    CatalogEntityType.ARTIST: ARTIST_RELATIONS,
    CatalogEntityType.LABEL: LABEL_RELATIONS,
    CatalogEntityType.RECORDING: RECORD_RELATIONS,
    CatalogEntityType.RELEASE: RECORD_RELATIONS,
}
# A lookup from a streaming page: song.link and the stores add the record's other pages.
LINK_FACETS = frozenset({Capability.IDENTITY, Capability.LINKS})

SOURCE_LABELS = {"lastfm": "Last.fm", "listenbrainz": "ListenBrainz", "musicbrainz": "MusicBrainz"}
MUSICBRAINZ_RELATIONS = frozenset(
    {RelationKind.MEMBER, RelationKind.PROJECT, RelationKind.ASSOCIATED}
)
MEMBER_RELATION = "member of band"
ID_KINDS = {kind.value: kind for kind in IdKind}


def lookup_config(settings: DeadwaxSettings, data_dir: Path) -> LookupConfig:
    """Map mixhound settings to the deadwax configuration."""
    secrets = {
        "lastfm": {"api_key": settings.lastfm_api_key},
        "discogs": {"token": settings.discogs_token},
        "youtube": {"api_key": settings.youtube_api_key},
        "spotify": {
            "client_id": settings.spotify_client_id,
            "client_secret": settings.spotify_client_secret,
        },
    }
    values: dict[str, object] = {
        "http": {"contact": settings.contact},
        "cache": {"enabled": settings.cache_enabled, "path": data_dir / "deadwax-cache"},
        "adapter_timeout": settings.adapter_timeout,
        "default_sources": DEFAULT_SOURCES if settings.sources is None else tuple(settings.sources),
        "sources": {
            name: {key: value for key, value in fields.items() if value is not None}
            for name, fields in secrets.items()
        },
    }
    return LookupConfig.model_validate(values)


@asynccontextmanager
async def open_catalog(
    settings: DeadwaxSettings, data_dir: Path, cache: Cache | None = None
) -> AsyncIterator[DeadwaxCatalog]:
    """Open the deadwax client shared by every lookup of the process."""
    uncached = settings.model_copy(update={"cache_enabled": False})
    async with (
        Deadwax(lookup_config(settings, data_dir)) as client,
        Deadwax(lookup_config(uncached, data_dir)) as fresh,
    ):
        signature = fingerprint(
            settings.sources,
            bool(settings.lastfm_api_key),
            bool(settings.discogs_token),
            bool(settings.youtube_api_key),
            bool(settings.spotify_client_id and settings.spotify_client_secret),
        )
        deep_sources = tuple(
            dict.fromkeys(
                (*(DEFAULT_SOURCES if settings.sources is None else settings.sources), "nts")
            )
        )
        yield DeadwaxCatalog(
            client,
            fresh=fresh,
            cache=cache if settings.cache_enabled else None,
            signature=signature,
            deep_sources=deep_sources,
        )


def _query(artist: str, title: str, version: str | None, isrc: str | None) -> TrackQuery:
    title, version = recording_title_and_version(title, version)
    # deadwax reads the version from the title, as catalogs print it.
    if version and version.casefold() not in title.casefold():
        title = f"{title} ({version})"
    ids = {IdKind.ISRC: isrc} if isrc else {}
    return TrackQuery(artist=artist, title=title, ids=ids)


def _entity_query(entity: CatalogEntity) -> Query | None:
    ids: dict[IdKind, str] = {}
    for item in entity.ids:
        if (kind := ID_KINDS.get(item.namespace)) is not None:
            ids.setdefault(kind, item.value)
    match entity.kind:
        case CatalogEntityType.ARTIST:
            return ArtistQuery(name=entity.name, ids=ids, url=entity.url)
        case CatalogEntityType.LABEL:
            return LabelQuery(name=entity.name, ids=ids, url=entity.url)
        case CatalogEntityType.RECORDING if entity.artist or entity.url:
            return TrackQuery(artist=entity.artist, title=entity.name, ids=ids, url=entity.url)
        case CatalogEntityType.RELEASE if entity.artist or entity.url:
            return AlbumQuery(artist=entity.artist, title=entity.name, ids=ids, url=entity.url)
        case _:
            return None


class DossierLookup(Protocol):
    """The catalog client's lookup operation."""

    async def lookup(self, request: Request, *, include: Collection[str] | None = None) -> Dossier:
        """Return the requested dossier."""
        ...

    async def release_tracklist(
        self, kind: IdKind, release_id: str, *, limit: int
    ) -> CatalogExpansion[ReleaseTrack]:
        """Read the tracklist of an exact edition."""
        ...

    async def work_performances(
        self, work_id: str, *, limit: int
    ) -> CatalogExpansion[WorkPerformance]:
        """Read the recordings associated with an exact work."""
        ...


class DeadwaxCatalog:
    """The track catalog backed by one long-lived deadwax client."""

    def __init__(
        self,
        client: DossierLookup,
        *,
        fresh: DossierLookup | None = None,
        cache: Cache | None = None,
        signature: str = "",
        deep_sources: tuple[str, ...] | None = None,
    ) -> None:
        self.client = client
        self.fresh = fresh
        self.cache = cache
        self.signature = signature
        self.deep_sources = deep_sources

    async def reference(
        self,
        artist: str,
        title: str,
        *,
        version: str | None = None,
        isrc: str | None = None,
        profile: CatalogProfile = "standard",
    ) -> CatalogRecording | None:
        """Return identity, tags, leads and previews of a reference, or None when unknown."""
        deep = profile != "standard"
        request = Request(
            query=_query(artist, title, version, isrc),
            facets=REFERENCE_FACETS,
            tags_per_source=TAGS_PER_SOURCE,
            relations=_deep_relations(REFERENCE_RELATIONS, covers=profile == "deep_covers")
            if deep
            else REFERENCE_RELATIONS,
        )
        return await self._recording_lookup(request, deep=deep)

    async def candidate(
        self, artist: str, title: str, *, version: str | None = None, isrc: str | None = None
    ) -> CatalogRecording | None:
        """Return identity, links, previews and descriptive facts of a candidate."""
        request = Request(
            query=_query(artist, title, version, isrc),
            facets=CANDIDATE_FACETS,
            tags_per_source=TAGS_PER_SOURCE,
            relations=CANDIDATE_RELATIONS,
        )
        return await self._recording_lookup(request)

    async def links(self, url: str) -> CatalogRecording | None:
        """Return identity and service links of the recording behind one of its pages."""
        request = Request(query=UnresolvedQuery(url=url), facets=LINK_FACETS)
        return await self._recording_lookup(request)

    async def explore(
        self, entity: CatalogEntity, *, profile: CatalogProfile = "standard"
    ) -> CatalogEntityFacts | None:
        """Fetch bounded evidence for a single entity, preserving its record kind."""
        query = _entity_query(entity)
        if query is None:
            return None
        deep = profile != "standard"
        relations = EXPLORATION_RELATIONS[entity.kind]
        result = await self._lookup(
            Request(
                query=query,
                facets=ENTITY_FACETS,
                tags_per_source=TAGS_PER_SOURCE,
                relations=_deep_relations(relations, covers=profile == "deep_covers")
                if deep
                else relations,
            ),
            deep=deep,
        )
        facts = _entity_facts(result) if result is not None else None
        return facts if facts is not None and facts.entity.kind is entity.kind else None

    async def enumerate_recordings(
        self, identifier: CatalogId, *, limit: int
    ) -> CatalogEntityFacts | None:
        """Request one exact catalog expansion under the current refresh policy."""
        kind = ID_KINDS.get(identifier.namespace)
        if (
            kind
            not in {
                IdKind.MUSICBRAINZ_RELEASE,
                IdKind.DISCOGS_RELEASE,
                IdKind.MUSICBRAINZ_WORK,
            }
            or not identifier.value
        ):
            return None
        source = "discogs" if kind is IdKind.DISCOGS_RELEASE else "musicbrainz"
        if self.deep_sources is not None and source not in self.deep_sources:
            return None
        client = self.fresh if refreshing() and self.fresh is not None else self.client
        try:
            result: CatalogExpansion[ReleaseTrack] | CatalogExpansion[WorkPerformance]
            if kind is IdKind.MUSICBRAINZ_WORK:
                result = await client.work_performances(identifier.value, limit=limit)
            else:
                result = await client.release_tracklist(kind, identifier.value, limit=limit)
        except InvalidQueryError:
            return None
        except DeadwaxError as failure:
            raise CatalogUnavailableError(str(failure)) from failure
        for problem in result.errors:
            log.debug(
                "catalog_source_error",
                source=problem.source,
                kind=problem.kind,
                reason=problem.reason,
            )
        entity = result.entity
        if entity is None or entity.ids.get(kind) != identifier.value:
            return None
        return CatalogEntityFacts(
            _catalog_entity(entity),
            (CatalogSource(source, entity.url),),
            relations=tuple(_expansion_relation(item) for item in result.items),
            partial=bool(result.errors),
            truncated=result.truncated,
        )

    async def _recording_lookup(
        self, request: Request, *, deep: bool = False
    ) -> CatalogRecording | None:
        result = await self._lookup(request, deep=deep)
        return recording(result) if result is not None else None

    async def _lookup(self, request: Request, *, deep: bool = False) -> Dossier | None:
        try:
            dossier = await self._request(request, deep=deep)
        except DeadwaxError as failure:
            raise CatalogUnavailableError(str(failure)) from failure
        for problem in dossier.errors:
            log.debug(
                "catalog_source_error",
                source=problem.source,
                kind=problem.kind,
                reason=problem.reason,
            )
        if not dossier.found:
            if any(
                problem.source == "musicbrainz" and problem.kind in UNAVAILABLE
                for problem in dossier.errors
            ):
                raise CatalogUnavailableError("MusicBrainz is unavailable")
            return None
        return dossier

    async def _request(self, request: Request, *, deep: bool = False) -> Dossier:
        client = self.fresh if refreshing() and self.fresh is not None else self.client

        async def lookup() -> Dossier:
            return await client.lookup(request, include=self.deep_sources if deep else None)

        if self.cache is None:
            return await lookup()
        private = False
        if isinstance(request.query, UnresolvedQuery):
            url = urlsplit(request.query.url)
            private = bool(url.query or url.username)
        space = CacheSpace("deadwax-v0.3-dossier-v1", None, private=private)
        key = fingerprint(
            self.signature,
            *(("deep-nts-v1",) if deep else ()),
            request.model_dump(mode="json", exclude={"facets"}),
            sorted(request.facets) if request.facets is not None else None,
        )
        return await remember(self.cache, space, key, lookup, DOSSIER)


def recording(dossier: Dossier) -> CatalogRecording | None:
    """Map a dossier to what mixhound reads; None without an artist and a title."""
    identity = dossier.identity
    if (
        not isinstance(identity, RecordIdentity)
        or identity.kind is EntityKind.ALBUM
        or identity.artist is None
        or identity.title is None
    ):
        return None
    artist_sources = {item.source for item in identity.artist.sources}
    title_sources = [item for item in identity.title.sources if item.source in artist_sources]
    confirmed = tuple(dict.fromkeys(i.source for i in title_sources if i.source in CATALOG_SOURCES))
    return CatalogRecording(
        artist=identity.artist.value,
        title=identity.title.value,
        confirmed_by=confirmed,
        mbid=_first_id(dossier, IdKind.MUSICBRAINZ_RECORDING),
        artist_mbids=tuple(
            item.value for item in identity.external_ids if item.kind is IdKind.MUSICBRAINZ_ARTIST
        ),
        isrcs=tuple(dict.fromkeys(item.value for item in identity.isrcs)),
        year=_year(identity.date.value if identity.date else None),
        tags=_tags(dossier),
        pages=tuple(
            CatalogPage(item.source, item.url)
            for item in dict.fromkeys(title_sources)
            if item.source in confirmed and item.url
        ),
        links=tuple(
            CatalogLink(
                link.sources[0].source if link.sources else link.service,
                link.url,
                link.target.value,
            )
            for link in dossier.links
        ),
        previews=_previews(dossier),
        leads=tuple(lead for relation in dossier.relations if (lead := _lead(relation))),
        facts=_facts(dossier),
        entity_facts=_entity_facts(dossier),
    )


def _first_id(dossier: Dossier, kind: IdKind) -> str | None:
    return next((item.value for item in dossier.identity.external_ids if item.kind is kind), None)


def _year(date: str | None) -> int | None:
    return int(date[:4]) if date and date[:4].isdigit() else None


def _sources(sources: list[Provenance]) -> tuple[CatalogSource, ...]:
    return tuple(CatalogSource(item.source, item.url) for item in sources)


def _catalog_entity(entity: Entity) -> CatalogEntity:
    return CatalogEntity(
        CatalogEntityType(entity.type.value),
        entity.name,
        ids=tuple(CatalogId(kind.value, value) for kind, value in entity.ids.items()),
        url=entity.url,
        artist=entity.artist,
        year=_year(entity.date),
    )


def _expansion_relation(item: ReleaseTrack | WorkPerformance) -> CatalogRelation:
    target = _catalog_entity(item.recording)
    sources = _sources(item.sources)
    if isinstance(item, ReleaseTrack):
        position = " / ".join(str(value) for value in (item.medium, item.position) if value)
        credit = " — ".join(value for value in (item.artist_credit, item.title) if value)
        artist = target.artist or item.artist_credit
        if normalize(artist or "") in {"various", "various artists"}:
            artist = None
        target = replace(
            target,
            artist=artist,
            ids=(*target.ids, *(CatalogId("isrc", isrc) for isrc in item.isrcs)),
        )
        return CatalogRelation(
            "tracklist", target, "release", sources, f"{position} {credit}".strip()
        )
    if item.version.kind not in {VersionKind.ORIGINAL, VersionKind.COVER}:
        version = item.version.detail or item.version.kind.value
        if normalize(version) not in normalize(target.name):
            target = replace(target, version=version)
    return CatalogRelation(
        "performance", target, "work", sources, ", ".join(item.attributes) or None
    )


def _performance_links(dossier: Dossier) -> tuple[CatalogRelation, ...]:
    if dossier.identity.kind is not EntityKind.TRACK:
        return ()
    links = {}
    for relation in dossier.relations:
        work_id = relation.target.ids.get(IdKind.MUSICBRAINZ_WORK)
        if relation.target.type is EntityType.WORK and work_id:
            links[work_id] = replace(
                _catalog_relation(relation), kind="performance_of", scope="recording"
            )
    for identifier in dossier.identity.external_ids:
        if identifier.kind is IdKind.MUSICBRAINZ_WORK and identifier.value not in links:
            work_id = identifier.value
            links[work_id] = CatalogRelation(
                "performance_of",
                CatalogEntity(
                    CatalogEntityType.WORK,
                    f"MusicBrainz work {work_id}",
                    ids=(CatalogId(identifier.kind.value, work_id),),
                    url=f"https://musicbrainz.org/work/{work_id}",
                ),
                "recording",
                _sources(identifier.sources),
            )
    return tuple(links.values())


def _entity_facts(dossier: Dossier) -> CatalogEntityFacts | None:
    identity = dossier.identity
    ids = tuple(CatalogId(item.kind.value, item.value) for item in identity.external_ids)
    if isinstance(identity, RecordIdentity):
        if identity.title is None or identity.artist is None:
            return None
        album = identity.kind is EntityKind.ALBUM
        ids = tuple(dict.fromkeys((*ids, *(CatalogId("isrc", i.value) for i in identity.isrcs))))
        entity = CatalogEntity(
            CatalogEntityType.RELEASE if album else CatalogEntityType.RECORDING,
            identity.title.value,
            ids=ids,
            url=dossier.query.url,
            artist=identity.artist.value,
            year=_year(identity.date.value if identity.date else None),
        )
        sources = _sources(identity.title.sources)
    else:
        if identity.name is None:
            return None
        entity = CatalogEntity(
            CatalogEntityType.ARTIST
            if isinstance(identity, ArtistIdentity)
            else CatalogEntityType.LABEL,
            identity.name.value,
            ids=ids,
            url=dossier.query.url,
            country=identity.country.value if identity.country else None,
            year=_year(identity.begin.value if identity.begin else None),
        )
        sources = _sources(identity.name.sources)

    primary = (
        {"date": identity.date}
        if isinstance(identity, RecordIdentity)
        else {
            "country": identity.country,
            "begin": identity.begin,
        }
    )
    attributes = []
    for field, value in primary.items():
        alternatives = next((d.values for d in identity.discrepancies if d.field == field), ())
        for observed in alternatives or ((value,) if value is not None else ()):
            if isinstance(observed.value, str):
                parsed = observed.value if field == "country" else _year(observed.value)
                if parsed is not None:
                    attributes.append(
                        CatalogAttribute(
                            "country" if field == "country" else "year",
                            parsed,
                            _sources(observed.sources),
                        )
                    )
    return CatalogEntityFacts(
        entity=entity,
        sources=sources,
        relations=(
            *(_catalog_relation(relation) for relation in dossier.relations),
            *_performance_links(dossier),
        ),
        credits=tuple(
            CatalogCredit(c.name, c.role, c.scope.value, _sources(c.sources), c.detail)
            for c in dossier.credits
        ),
        tags=tuple(
            CatalogTag(t.name, t.kind.value, t.scope.value, _sources(t.sources), t.context_url)
            for t in dossier.tags
        ),
        texts=tuple(
            CatalogText(t.kind.value, t.scope.value, t.body[:TEXT_EXCERPT], _sources(t.sources))
            for t in dossier.texts[:12]
        ),
        attributes=tuple(attributes),
        listeners=tuple(
            CatalogListeners(m.value, m.scope.value, _sources(m.sources))
            for m in dossier.metrics
            if m.kind is MetricKind.LISTENERS
        ),
    )


def _catalog_relation(relation: Relation) -> CatalogRelation:
    target = relation.target
    return CatalogRelation(
        kind=relation.kind.value,
        target=_catalog_entity(target),
        scope=relation.scope.value,
        sources=_sources(relation.sources),
        note=relation.note,
        similarity=tuple(
            CatalogSimilarity(
                CatalogSource(item.provenance.source, item.provenance.url), item.score, item.rank
            )
            for item in relation.similarity_observations
        ),
    )


def _tags(dossier: Dossier) -> dict[str, tuple[str, ...]]:
    by_source: dict[str, list[str]] = {}
    for tag in dossier.tags:
        for provenance in tag.sources:
            names = by_source.setdefault(provenance.source, [])
            if tag.name not in names:
                names.append(tag.name)
    return {source: tuple(names) for source, names in by_source.items()}


def _previews(dossier: Dossier) -> tuple[Preview, ...]:
    found = [
        Preview(
            link.sources[0].source if link.sources else link.service, link.url, link.preview_url
        )
        for link in dossier.links
        if link.preview_url
    ]

    def rank(preview: Preview) -> int:
        return (
            PREVIEW_ORDER.index(preview.source)
            if preview.source in PREVIEW_ORDER
            else len(PREVIEW_ORDER)
        )

    return tuple(sorted(found, key=rank))


def _lead(relation: Relation) -> CatalogLead | None:
    """A relation that names a lead, with V1's source and relation wording."""
    source = relation.sources[0].source if relation.sources else ""
    target = relation.target
    group: LeadGroup
    title: str | None = None
    if relation.kind is RelationKind.SIMILAR and target.type is EntityType.RECORDING:
        if source != "lastfm" or not target.artist:
            return None
        group, wording, title, artist = (
            "lastfm_similar_tracks",
            "similar track",
            target.name,
            target.artist,
        )
    elif relation.kind is RelationKind.SIMILAR_ARTIST_RECORDING:
        if source != "listenbrainz" or not target.artist:
            return None
        group, wording, title, artist = (
            "lb_radio",
            "recording by a similar artist",
            target.name,
            target.artist,
        )
    elif relation.kind is RelationKind.SIMILAR and target.type is EntityType.ARTIST:
        if source not in {"lastfm", "listenbrainz"}:
            return None
        group = "lastfm_similar_artists" if source == "lastfm" else "lb_similar_artists"
        wording, artist = "similar artist", target.name
    elif relation.kind in MUSICBRAINZ_RELATIONS and source == "musicbrainz":
        group, artist = "musicbrainz_relations", target.name
        wording = (
            (relation.note or "").split(":", 1)[0].strip()
            if relation.kind is RelationKind.ASSOCIATED
            else MEMBER_RELATION
        )
    else:
        return None
    return CatalogLead(group, artist, title, SOURCE_LABELS[source], wording, target.url)


def _facts(dossier: Dossier) -> tuple[DossierFact, ...]:
    facts: list[DossierFact] = []
    for credit in dossier.credits:
        detail = f" ({credit.detail})" if credit.detail else ""
        facts.append(_fact("credit", f"{credit.role}: {credit.name}{detail}", credit.sources))
    for text in dossier.texts:
        heading = " — ".join(part for part in (text.publication, text.title) if part)
        body = text.body[:TEXT_EXCERPT]
        facts.append(
            _fact(
                f"text:{text.kind.value}", f"{heading}: {body}" if heading else body, text.sources
            )
        )
    for relation in dossier.relations:
        who = (
            f"{relation.target.artist} — {relation.target.name}"
            if relation.target.artist
            else relation.target.name
        )
        note = f" ({relation.note})" if relation.note else ""
        facts.append(_fact(f"relation:{relation.kind.value}", f"{who}{note}", relation.sources))
    return tuple(facts)


def _fact(kind: str, text: str, sources: list[Provenance]) -> DossierFact:
    first = sources[0] if sources else Provenance(source="")
    return DossierFact(kind, text, first.source, first.url)
