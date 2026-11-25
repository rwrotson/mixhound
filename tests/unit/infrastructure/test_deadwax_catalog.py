from collections.abc import Collection
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from deadwax import (
    AdapterError,
    AlbumQuery,
    ArtistIdentity,
    ArtistQuery,
    Capability,
    CatalogExpansion,
    Credit,
    Deadwax,
    DeadwaxError,
    Dossier,
    Entity,
    EntityKind,
    EntityType,
    ErrorKind,
    ExternalId,
    IdKind,
    LabelIdentity,
    Link,
    LinkTarget,
    Metric,
    MetricKind,
    Provenance,
    RecordIdentity,
    Relation,
    RelationKind,
    ReleaseTrack,
    Request,
    Scope,
    SimilarityObservation,
    Sourced,
    Tag,
    TagKind,
    Text,
    TextKind,
    TrackQuery,
    UnresolvedQuery,
    VersionInfo,
    VersionKind,
    WorkPerformance,
)
from pydantic import SecretStr

from mixhound.config import DeadwaxSettings
from mixhound.infrastructure.cache import MemoryCache
from mixhound.infrastructure.catalogs.deadwax import (
    CANDIDATE_FACETS,
    LINK_FACETS,
    DeadwaxCatalog,
    lookup_config,
    open_catalog,
    recording,
)
from mixhound.services.cache import run_reuse
from mixhound.services.ports import (
    CatalogCredit,
    CatalogEntity,
    CatalogEntityType,
    CatalogId,
    CatalogLead,
    CatalogListeners,
    CatalogSimilarity,
    CatalogSource,
    CatalogTag,
    CatalogUnavailableError,
    DossierFact,
    Preview,
)

MB = "https://musicbrainz.org"


def by(*sources: str) -> list[Provenance]:
    return [Provenance(source=source, url=f"https://{source}.example/track") for source in sources]


def dossier(**facts: object) -> Dossier:
    identity = RecordIdentity(
        artist=Sourced(value="Radiohead", sources=by("musicbrainz", "itunes", "lastfm")),
        title=Sourced(value="Reckoner", sources=by("musicbrainz", "itunes", "odesli")),
    )
    return Dossier.model_validate(
        {
            "query": TrackQuery(artist="Radiohead", title="Reckoner"),
            "identity": identity,
            "generated_at": datetime(2026, 11, 20, tzinfo=UTC),
            **facts,
        }
    )


def relation(
    kind: RelationKind,
    source: str,
    name: str,
    *,
    track_by: str | None = None,
    note: str | None = None,
) -> Relation:
    """A relation to an artist, or to a recording when `track_by` names its artist ("" for none)."""
    target = EntityType.ARTIST if track_by is None else EntityType.RECORDING
    return Relation(
        kind=kind,
        target=Entity(type=target, name=name, artist=track_by or None, url=f"{MB}/{name}"),
        note=note,
        scope=Scope.ARTIST,
        sources=[Provenance(source=source)],
    )


class FakeClient:
    def __init__(self, result: Dossier | Exception) -> None:
        self.result = result
        self.requests: list[Request] = []
        self.releases = CatalogExpansion[ReleaseTrack]()
        self.works = CatalogExpansion[WorkPerformance]()
        self.expansions: list[tuple[IdKind, str, int]] = []

    async def lookup(self, request: Request, *, include: Collection[str] | None = None) -> Dossier:
        self.requests.append(request)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    async def release_tracklist(
        self, kind: IdKind, release_id: str, *, limit: int
    ) -> CatalogExpansion[ReleaseTrack]:
        self.expansions.append((kind, release_id, limit))
        if isinstance(self.result, Exception):
            raise self.result
        return self.releases

    async def work_performances(
        self, work_id: str, *, limit: int
    ) -> CatalogExpansion[WorkPerformance]:
        self.expansions.append((IdKind.MUSICBRAINZ_WORK, work_id, limit))
        return self.works


def catalog(result: Dossier | Exception) -> tuple[DeadwaxCatalog, FakeClient]:
    client = FakeClient(result)
    return DeadwaxCatalog(client), client


async def test_catalog_enumeration_keeps_partial_tracklist_and_work_provenance() -> None:
    client = FakeClient(dossier())
    fresh = FakeClient(dossier())
    adapter = DeadwaxCatalog(client, fresh=fresh)
    release_page = "https://www.discogs.com/release/10"
    work_page = f"{MB}/work/work"
    recording = Entity(
        type=EntityType.RECORDING,
        name="Song",
        ids={IdKind.MUSICBRAINZ_RECORDING: "recording"},
    )
    client.releases = CatalogExpansion[ReleaseTrack](
        entity=Entity(
            type=EntityType.RELEASE,
            name="Tape",
            ids={IdKind.DISCOGS_RELEASE: "10"},
            url=release_page,
        ),
        items=[
            ReleaseTrack(
                title="Printed Song",
                artist_credit="Exact Credit",
                position="A1",
                recording=recording,
                isrcs=["USXXX2300001"],
                sources=[Provenance(source="discogs", url=release_page)],
            )
        ],
        truncated=True,
        errors=[AdapterError(source="discogs", kind=ErrorKind.FAILED, reason="incomplete")],
    )
    fresh.works = CatalogExpansion[WorkPerformance](
        entity=Entity(
            type=EntityType.WORK, name="Work", ids={IdKind.MUSICBRAINZ_WORK: "work"}, url=work_page
        ),
        items=[
            WorkPerformance(
                recording=recording,
                version=VersionInfo(kind=VersionKind.LIVE, detail="live"),
                attributes=["live", "cover"],
                sources=[Provenance(source="musicbrainz", url=work_page)],
            )
        ],
    )
    tracklist = await adapter.enumerate_recordings(CatalogId("discogs_release", "10"), limit=3)
    with run_reuse(None, refresh=True, hit=lambda _: None):
        performances = await adapter.enumerate_recordings(
            CatalogId("musicbrainz_work", "work"), limit=4
        )
    assert tracklist
    assert tracklist.partial
    assert tracklist.truncated
    assert performances
    assert not performances.partial
    (track,) = tracklist.relations
    (performance,) = performances.relations
    assert (track.scope, track.note, track.target.artist) == (
        "release",
        "A1 Exact Credit — Printed Song",
        "Exact Credit",
    )
    assert track.target.ids == (
        CatalogId("musicbrainz_recording", "recording"),
        CatalogId("isrc", "USXXX2300001"),
    )
    assert track.sources == (CatalogSource("discogs", release_page),)
    assert performances.entity.ids == (CatalogId("musicbrainz_work", "work"),)
    assert (performance.scope, performance.note, performance.target.version) == (
        "work",
        "live, cover",
        "live",
    )
    assert performance.sources == (CatalogSource("musicbrainz", work_page),)
    assert client.expansions == [(IdKind.DISCOGS_RELEASE, "10", 3)]
    assert fresh.expansions == [(IdKind.MUSICBRAINZ_WORK, "work", 4)]


async def test_enumeration_skips_group_ids_and_keeps_missing_sources_local() -> None:
    adapter, client = catalog(dossier())
    assert await adapter.enumerate_recordings(CatalogId("discogs_master", "10"), limit=3) is None
    assert await adapter.enumerate_recordings(CatalogId("discogs_release", ""), limit=3) is None
    assert not client.expansions
    assert await adapter.enumerate_recordings(CatalogId("discogs_release", "10"), limit=3) is None
    failing, _ = catalog(DeadwaxError("offline"))
    with pytest.raises(CatalogUnavailableError, match="offline"):
        await failing.enumerate_recordings(CatalogId("discogs_release", "10"), limit=3)


async def test_recording_work_id_retains_source_when_work_relations_are_absent() -> None:
    adapter, _ = catalog(
        dossier(
            identity=RecordIdentity(
                kind=EntityKind.TRACK,
                artist=Sourced(value="Radiohead", sources=by("musicbrainz")),
                title=Sourced(value="Reckoner", sources=by("musicbrainz")),
                external_ids=[
                    ExternalId(
                        kind=IdKind.MUSICBRAINZ_WORK, value="work", sources=by("musicbrainz")
                    )
                ],
            )
        )
    )
    found = await adapter.reference("Radiohead", "Reckoner", profile="deep")
    assert found
    assert found.entity_facts
    (relation,) = found.entity_facts.relations
    assert relation.kind == "performance_of"
    assert relation.target.kind is CatalogEntityType.WORK
    assert relation.target.ids == (CatalogId("musicbrainz_work", "work"),)
    assert relation.sources == (CatalogSource("musicbrainz", "https://musicbrainz.example/track"),)


async def test_public_catalog_results_cross_investigations_and_refresh_uses_fresh_client() -> None:
    first = FakeClient(dossier())
    second = FakeClient(dossier(identity=RecordIdentity()))
    adapter = DeadwaxCatalog(first, fresh=second, cache=MemoryCache())
    for refresh in (False, False, True, False):
        with run_reuse(uuid4(), refresh=refresh, hit=lambda _: None):
            result = await adapter.reference("Radiohead", "Reckoner")
            if not second.requests:
                assert result is not None
            else:
                assert result is None
    assert len(first.requests) == len(second.requests) == 1


def test_identity_is_confirmed_by_catalogs_that_matched_artist_and_title() -> None:
    found = recording(
        dossier(
            identity=RecordIdentity(
                artist=Sourced(value="Radiohead", sources=by("musicbrainz", "itunes", "lastfm")),
                title=Sourced(value="Reckoner", sources=by("musicbrainz", "itunes", "odesli")),
                date=Sourced(value="2007-10-10", sources=by("musicbrainz")),
                isrcs=[Sourced(value="GBSTK0700005", sources=by("musicbrainz"))] * 2,
                external_ids=[
                    ExternalId(
                        kind=IdKind.MUSICBRAINZ_RECORDING, value="rec", sources=by("musicbrainz")
                    ),
                    ExternalId(
                        kind=IdKind.MUSICBRAINZ_ARTIST, value="a1", sources=by("musicbrainz")
                    ),
                    ExternalId(
                        kind=IdKind.MUSICBRAINZ_ARTIST, value="a2", sources=by("musicbrainz")
                    ),
                ],
            )
        )
    )

    assert found is not None
    assert found.confirmed
    assert found.confirmed_by == ("musicbrainz", "itunes")
    assert (found.mbid, found.artist_mbids, found.isrcs, found.year) == (
        "rec",
        ("a1", "a2"),
        ("GBSTK0700005",),
        2007,
    )
    assert [(page.source, page.url) for page in found.pages] == [
        ("musicbrainz", "https://musicbrainz.example/track"),
        ("itunes", "https://itunes.example/track"),
    ]


def test_a_recording_only_aggregators_know_is_not_confirmed() -> None:
    found = recording(
        dossier(
            identity=RecordIdentity(
                artist=Sourced(value="Radiohead", sources=by("lastfm", "odesli")),
                title=Sourced(value="Reckoner", sources=by("lastfm", "odesli")),
                date=Sourced(value="unknown", sources=by("lastfm")),
            )
        )
    )

    assert found is not None
    assert not found.confirmed
    assert (found.pages, found.mbid, found.year) == ((), None, None)


def test_a_dossier_without_an_artist_is_not_a_recording() -> None:
    assert (
        recording(dossier(identity=RecordIdentity(title=Sourced(value="X", sources=by("itunes")))))
        is None
    )


def test_tags_are_grouped_by_source_in_order() -> None:
    found = recording(
        dossier(
            tags=[
                Tag(scope=Scope.RECORDING, name="art rock", sources=by("musicbrainz", "lastfm")),
                Tag(scope=Scope.RECORDING, name="alternative", sources=by("lastfm")),
                Tag(scope=Scope.RECORDING, name="art rock", sources=by("lastfm")),
            ]
        )
    )

    assert found is not None
    assert found.tags == {"musicbrainz": ("art rock",), "lastfm": ("art rock", "alternative")}


def test_links_and_previews_keep_their_source_and_preview_order() -> None:
    found = recording(
        dossier(
            links=[
                Link(
                    service="bandcamp",
                    url="https://a.bandcamp.com/track/r",
                    target=LinkTarget.TRACK,
                    preview_url="https://bc/stream",
                    sources=by("bandcamp"),
                ),
                Link(
                    service="youtube",
                    url="https://www.youtube.com/watch?v=x",
                    target=LinkTarget.TRACK,
                    sources=by("youtube"),
                ),
                Link(
                    service="deezer",
                    url="https://www.deezer.com/track/1",
                    target=LinkTarget.TRACK,
                    preview_url="https://dz/clip",
                    sources=by("deezer"),
                ),
                Link(
                    service="itunes",
                    url="https://music.apple.com/x",
                    target=LinkTarget.TRACK,
                    preview_url="https://it/clip",
                    sources=by("itunes"),
                ),
                Link(
                    service="spotify",
                    url="https://open.spotify.com/album/1",
                    target=LinkTarget.ALBUM,
                    preview_url="https://sp/clip",
                    sources=[],
                ),
            ]
        )
    )

    assert found is not None
    assert [(link.source, link.target) for link in found.links] == [
        ("bandcamp", "track"),
        ("youtube", "track"),
        ("deezer", "track"),
        ("itunes", "track"),
        ("spotify", "album"),
    ]
    assert found.previews == (
        Preview("itunes", "https://music.apple.com/x", "https://it/clip"),
        Preview("spotify", "https://open.spotify.com/album/1", "https://sp/clip"),
        Preview("bandcamp", "https://a.bandcamp.com/track/r", "https://bc/stream"),
        Preview("deezer", "https://www.deezer.com/track/1", "https://dz/clip"),
    )


def test_relations_become_leads_with_v1_wording() -> None:
    found = recording(
        dossier(
            relations=[
                relation(
                    RelationKind.SIMILAR,
                    "lastfm",
                    "Nude",
                    track_by="Radiohead",
                    note="match 0.9",
                ),
                relation(
                    RelationKind.SIMILAR,
                    "listenbrainz",
                    "Videotape",
                    track_by="Radiohead",
                ),
                relation(RelationKind.SIMILAR, "lastfm", "Untitled", track_by=""),
                relation(
                    RelationKind.SIMILAR_ARTIST_RECORDING,
                    "listenbrainz",
                    "Black Swan",
                    track_by="Thom Yorke",
                ),
                relation(
                    RelationKind.SIMILAR_ARTIST_RECORDING, "listenbrainz", "Anonymous", track_by=""
                ),
                relation(RelationKind.SIMILAR, "listenbrainz", "Atoms for Peace"),
                relation(RelationKind.SIMILAR, "lastfm", "Portishead"),
                relation(RelationKind.SIMILAR, "discogs", "Elsewhere"),
                relation(RelationKind.MEMBER, "musicbrainz", "Jonny Greenwood", note="guitar"),
                relation(RelationKind.PROJECT, "musicbrainz", "The Smile"),
                relation(
                    RelationKind.ASSOCIATED,
                    "musicbrainz",
                    "Nigel Godrich",
                    note="producer: original",
                ),
                relation(RelationKind.MEMBER, "discogs", "Ed O'Brien"),
                relation(RelationKind.LABEL, "musicbrainz", "XL"),
            ]
        )
    )

    assert found is not None
    assert found.leads == (
        CatalogLead(
            "lastfm_similar_tracks", "Radiohead", "Nude", "Last.fm", "similar track", f"{MB}/Nude"
        ),
        CatalogLead(
            "lb_radio",
            "Thom Yorke",
            "Black Swan",
            "ListenBrainz",
            "recording by a similar artist",
            f"{MB}/Black Swan",
        ),
        CatalogLead(
            "lb_similar_artists",
            "Atoms for Peace",
            None,
            "ListenBrainz",
            "similar artist",
            f"{MB}/Atoms for Peace",
        ),
        CatalogLead(
            "lastfm_similar_artists",
            "Portishead",
            None,
            "Last.fm",
            "similar artist",
            f"{MB}/Portishead",
        ),
        CatalogLead(
            "musicbrainz_relations",
            "Jonny Greenwood",
            None,
            "MusicBrainz",
            "member of band",
            f"{MB}/Jonny Greenwood",
        ),
        CatalogLead(
            "musicbrainz_relations",
            "The Smile",
            None,
            "MusicBrainz",
            "member of band",
            f"{MB}/The Smile",
        ),
        CatalogLead(
            "musicbrainz_relations",
            "Nigel Godrich",
            None,
            "MusicBrainz",
            "producer",
            f"{MB}/Nigel Godrich",
        ),
    )


def test_credits_texts_and_relations_become_facts_with_sources() -> None:
    found = recording(
        dossier(
            credits=[
                Credit(
                    scope=Scope.RECORDING,
                    role="producer",
                    name="Nigel Godrich",
                    sources=by("discogs"),
                ),
                Credit(
                    scope=Scope.RECORDING,
                    role="vocals",
                    name="Thom Yorke",
                    detail="lead",
                    sources=[],
                ),
            ],
            texts=[
                Text(
                    scope=Scope.RECORDING,
                    kind=TextKind.REVIEW,
                    body="x" * 700,
                    publication="Pitchfork",
                    title="In Rainbows",
                    sources=by("pitchfork"),
                ),
                Text(
                    scope=Scope.RECORDING,
                    kind=TextKind.WIKI,
                    body="A song.",
                    sources=by("wikipedia"),
                ),
            ],
            relations=[
                relation(RelationKind.LABEL, "musicbrainz", "XL"),
                relation(
                    RelationKind.REMIX_OF,
                    "discogs",
                    "Reckoner",
                    track_by="Radiohead",
                    note="remix",
                ),
            ],
        )
    )

    assert found is not None
    assert found.facts == (
        DossierFact(
            "credit", "producer: Nigel Godrich", "discogs", "https://discogs.example/track"
        ),
        DossierFact("credit", "vocals: Thom Yorke (lead)", "", None),
        DossierFact(
            "text:review",
            "Pitchfork — In Rainbows: " + "x" * 600,
            "pitchfork",
            "https://pitchfork.example/track",
        ),
        DossierFact("text:wiki", "A song.", "wikipedia", "https://wikipedia.example/track"),
        DossierFact("relation:label", "XL", "musicbrainz", None),
        DossierFact("relation:remix_of", "Radiohead — Reckoner (remix)", "discogs", None),
    )


async def test_reference_asks_for_identity_tags_leads_and_previews() -> None:
    adapter, client = catalog(dossier())

    found = await adapter.reference("Radiohead", "Reckoner", version="Remix", isrc="gbstk0700005")

    assert found is not None
    request = client.requests[0]
    assert request.facets == frozenset(
        {
            Capability.IDENTITY,
            Capability.TAGS,
            Capability.RELATIONS,
            Capability.PREVIEWS,
            Capability.CREDITS,
            Capability.METRICS,
            Capability.TEXTS,
        }
    )
    assert request.tags_per_source == 8
    assert isinstance(request.query, TrackQuery)
    assert request.query.title == "Reckoner (Remix)"
    assert request.query.ids == {IdKind.ISRC: "GBSTK0700005"}
    assert request.relations is not None
    assert {(limit.kind, limit.target, limit.per_source) for limit in request.relations} == {
        (RelationKind.SIMILAR, EntityType.RECORDING, 15),
        (RelationKind.SIMILAR, EntityType.ARTIST, 8),
        (RelationKind.SIMILAR_ARTIST_RECORDING, None, 16),
        (RelationKind.MEMBER, None, 6),
        (RelationKind.PROJECT, None, 6),
        (RelationKind.ASSOCIATED, EntityType.ARTIST, 6),
        (RelationKind.LABEL, None, 3),
        (RelationKind.APPEARS_ON, None, 3),
        (RelationKind.REMIX_OF, None, 3),
        (RelationKind.COVER_OF, None, 3),
        (RelationKind.SAMPLES, None, 5),
        (RelationKind.COMPILATION, EntityType.RELEASE, 3),
        (RelationKind.REMIXED_BY, EntityType.RECORDING, 3),
        (RelationKind.COVERED_BY, EntityType.RECORDING, 3),
        (RelationKind.SAMPLED_BY, EntityType.RECORDING, 5),
    }


async def test_candidate_asks_for_links_and_descriptive_facets() -> None:
    adapter, client = catalog(dossier())

    await adapter.candidate("Radiohead", "Reckoner (Remix)", version="remix")

    request = client.requests[0]
    assert request.facets == CANDIDATE_FACETS
    assert isinstance(request.query, TrackQuery)
    assert request.query.title == "Reckoner (Remix)"
    assert request.query.ids == {}
    assert request.relations is not None
    assert all(limit.kind is not RelationKind.SIMILAR for limit in request.relations)


async def test_links_start_from_the_page_url() -> None:
    adapter, client = catalog(dossier())

    found = await adapter.links("https://open.spotify.com/track/abc")

    assert found is not None
    request = client.requests[0]
    assert request.facets == LINK_FACETS
    assert isinstance(request.query, UnresolvedQuery)
    assert request.query.url == "https://open.spotify.com/track/abc"


@pytest.mark.parametrize(
    "identity",
    [
        ArtistIdentity(name=Sourced(value="Radiohead", sources=by("musicbrainz"))),
        LabelIdentity(name=Sourced(value="XL", sources=by("discogs"))),
        RecordIdentity(
            kind=EntityKind.ALBUM,
            artist=Sourced(value="Radiohead", sources=by("musicbrainz")),
            title=Sourced(value="In Rainbows", sources=by("musicbrainz")),
        ),
        RecordIdentity(artist=Sourced(value="Radiohead", sources=by("musicbrainz"))),
    ],
)
async def test_links_returns_only_recordings(
    identity: ArtistIdentity | LabelIdentity | RecordIdentity,
) -> None:
    adapter, _ = catalog(dossier(identity=identity))

    assert await adapter.links("https://open.spotify.com/track/abc") is None


def test_recording_preserves_merged_similarity_observations_in_source_order() -> None:
    lastfm, lb = by("lastfm", "listenbrainz")
    found = recording(
        dossier(
            relations=[
                Relation(
                    kind=RelationKind.SIMILAR,
                    target=Entity(
                        type=EntityType.RECORDING,
                        name="Nude",
                        artist="Radiohead",
                        ids={IdKind.MUSICBRAINZ_RECORDING: "nude"},
                    ),
                    scope=Scope.RECORDING,
                    sources=[lastfm, lb],
                    similarity_observations=[
                        SimilarityObservation(provenance=lastfm, score=0.0, rank=1),
                        SimilarityObservation(provenance=lb, score=0.9123456789012, rank=4),
                    ],
                ),
                Relation(
                    kind=RelationKind.SIMILAR_ARTIST_RECORDING,
                    target=Entity(
                        type=EntityType.RECORDING, name="Black Swan", artist="Thom Yorke"
                    ),
                    scope=Scope.ARTIST,
                    sources=[lb],
                    similarity_observations=[SimilarityObservation(provenance=lb, rank=7)],
                ),
            ],
        )
    )

    assert found is not None
    assert found.entity_facts is not None
    similar, radio = found.entity_facts.relations
    assert similar.target.ids == (CatalogId("musicbrainz_recording", "nude"),)
    assert similar.sources == tuple(CatalogSource(item.source, item.url) for item in (lastfm, lb))
    lastfm_source, lb_source = similar.sources
    assert similar.similarity == (
        CatalogSimilarity(lastfm_source, 0.0, 1),
        CatalogSimilarity(lb_source, 0.9123456789012, 4),
    )
    assert radio.similarity == (CatalogSimilarity(lb_source, None, 7),)


async def test_explore_artist_preserves_country_year_styles_credits_and_listeners() -> None:
    sources = by("lastfm")
    adapter, client = catalog(
        dossier(
            identity=ArtistIdentity(
                name=Sourced(value="Björk", sources=sources),
                country=Sourced(value="IS", sources=by("musicbrainz")),
                begin=Sourced(value="1965-11-21", sources=by("musicbrainz")),
            ),
            tags=[Tag(name="art pop", kind=TagKind.STYLE, scope=Scope.ARTIST, sources=sources)],
            credits=[Credit(name="Björk", role="vocals", scope=Scope.ARTIST, sources=sources)],
            metrics=[
                Metric(kind=MetricKind.LISTENS, value=8000, scope=Scope.ARTIST, sources=sources),
                Metric(kind=MetricKind.LISTENERS, value=1234, scope=Scope.ARTIST, sources=sources),
            ],
        )
    )
    target = CatalogEntity(
        CatalogEntityType.ARTIST,
        "Björk",
        ids=(CatalogId("musicbrainz_artist", "bjork"), CatalogId("unknown", "ignore")),
    )

    found = await adapter.explore(target)

    assert found is not None
    assert found.entity == CatalogEntity(CatalogEntityType.ARTIST, "Björk", country="IS", year=1965)
    provenance = (CatalogSource("lastfm", "https://lastfm.example/track"),)
    assert found.credits == (CatalogCredit("Björk", "vocals", "artist", provenance),)
    assert found.tags == (CatalogTag("art pop", "style", "artist", provenance),)
    assert found.listeners == (CatalogListeners(1234, "artist", provenance),)
    (request,) = client.requests
    assert request.query == ArtistQuery(name="Björk", ids={IdKind.MUSICBRAINZ_ARTIST: "bjork"})
    assert request.relations
    assert all(limit.per_source <= 8 for limit in request.relations)


@pytest.mark.parametrize(
    ("target", "query", "result_kind"),
    [
        (
            CatalogEntity(CatalogEntityType.RECORDING, "Reckoner", artist="Radiohead"),
            TrackQuery(artist="Radiohead", title="Reckoner"),
            EntityKind.TRACK,
        ),
        (
            CatalogEntity(
                CatalogEntityType.RELEASE,
                "In Rainbows",
                url="https://www.discogs.com/release/10",
                ids=(CatalogId("discogs_release", "10"),),
            ),
            AlbumQuery(
                title="In Rainbows",
                url="https://www.discogs.com/release/10",
                ids={IdKind.DISCOGS_RELEASE: "10"},
            ),
            EntityKind.ALBUM,
        ),
    ],
)
async def test_explore_release_or_recording_with_one_request(
    target: CatalogEntity, query: TrackQuery | AlbumQuery, result_kind: EntityKind
) -> None:
    adapter, client = catalog(
        dossier(
            identity=RecordIdentity(
                kind=result_kind,
                artist=Sourced(value="Radiohead", sources=by("discogs")),
                title=Sourced(value=target.name, sources=by("discogs")),
            )
        )
    )

    found = await adapter.explore(target)

    assert found is not None
    assert found.entity.kind is target.kind
    assert found.entity.artist == "Radiohead"
    (request,) = client.requests
    assert request.query == query
    assert request.relations
    assert all(limit.per_source <= 6 for limit in request.relations)


@pytest.mark.parametrize("kind", [CatalogEntityType.RECORDING, CatalogEntityType.RELEASE])
async def test_explore_record_without_artist_or_url_ignores_the_title(
    kind: CatalogEntityType,
) -> None:
    adapter, client = catalog(dossier())

    assert await adapter.explore(CatalogEntity(kind, "Reckoner")) is None
    assert not client.requests


async def test_explore_does_not_replace_a_label_with_a_recording() -> None:
    adapter, _ = catalog(dossier())

    assert await adapter.explore(CatalogEntity(CatalogEntityType.LABEL, "XL")) is None


async def test_explore_label_reads_real_hierarchy_and_caps_catalog_releases(tmp_path: Path) -> None:
    routes = {
        "/labels/5": {
            "id": 5,
            "name": "Label",
            "parent_label": {"id": 6, "name": "Parent"},
            "sublabels": [{"id": 7, "name": "Imprint"}],
        },
        "/labels/5/releases": {
            "releases": [
                {"id": i, "title": f"Album {i}", "artist": "Artist", "year": 2010}
                for i in range(10, 21)
            ]
            + [{"id": 21, "title": "Uncredited"}],
        },
    }
    paths: list[str] = []

    def response(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.discogs.com"
        paths.append(request.url.path)
        return httpx.Response(200, json=routes[request.url.path])

    config = lookup_config(DeadwaxSettings(sources=["discogs"], cache_enabled=False), tmp_path)
    label = CatalogEntity(CatalogEntityType.LABEL, "Label", ids=(CatalogId("discogs_label", "5"),))
    async with Deadwax(config, transport=httpx.MockTransport(response)) as client:
        found = await DeadwaxCatalog(client).explore(label)

    assert paths == ["/labels/5", "/labels/5/releases"]
    assert found is not None
    assert found.entity.ids == label.ids
    parent, child, *releases = found.relations
    assert (parent.kind, parent.target.name, parent.target.ids) == (
        "parent_label",
        "Parent",
        (CatalogId("discogs_label", "6"),),
    )
    assert (child.kind, child.target.name, child.target.ids) == (
        "sublabel",
        "Imprint",
        (CatalogId("discogs_label", "7"),),
    )
    assert len(releases) == 8
    assert all(link.kind == "label_release" for link in releases)
    assert all(
        link.sources == (CatalogSource("discogs", "https://www.discogs.com/label/5"),)
        for link in found.relations
    )
    assert releases[0].target == CatalogEntity(
        CatalogEntityType.RELEASE,
        "Album 10",
        ids=(CatalogId("discogs_release", "10"),),
        url="https://www.discogs.com/release/10",
        artist="Artist",
        year=2010,
    )


async def test_an_unknown_recording_is_none() -> None:
    missing = dossier(
        identity=RecordIdentity(),
        errors=[AdapterError(source="musicbrainz", kind=ErrorKind.NOT_FOUND, reason="no match")],
    )

    assert await catalog(missing)[0].candidate("Nobody", "Nothing") is None


@pytest.mark.parametrize(
    "kind", [ErrorKind.FAILED, ErrorKind.TIMEOUT, ErrorKind.BLOCKED, ErrorKind.RATE_LIMITED]
)
async def test_a_failing_identity_source_makes_the_catalog_unavailable(kind: ErrorKind) -> None:
    failed = dossier(
        identity=RecordIdentity(),
        errors=[AdapterError(source="musicbrainz", kind=kind, reason="down")],
    )

    with pytest.raises(CatalogUnavailableError, match="MusicBrainz"):
        await catalog(failed)[0].candidate("Radiohead", "Reckoner")


async def test_a_deadwax_error_makes_the_catalog_unavailable() -> None:
    with pytest.raises(CatalogUnavailableError, match="broken"):
        await catalog(DeadwaxError("broken"))[0].reference("Radiohead", "Reckoner")


def test_lookup_config_maps_settings_and_secrets(tmp_path: Path) -> None:
    settings = DeadwaxSettings(
        contact="ops@example.org",
        adapter_timeout=12,
        sources=["musicbrainz", "itunes"],
        cache_enabled=False,
        lastfm_api_key=SecretStr("lf"),
        spotify_client_id=SecretStr("id"),
    )

    config = lookup_config(settings, tmp_path)

    assert config.http.contact == "ops@example.org"
    assert (config.adapter_timeout, config.default_sources) == (12, ("musicbrainz", "itunes"))
    assert (config.cache.enabled, config.cache.path) == (False, tmp_path / "deadwax-cache")
    assert config.sources.lastfm.api_key == SecretStr("lf")
    assert config.sources.spotify.client_id == SecretStr("id")
    assert config.sources.discogs.token is None
    assert lookup_config(DeadwaxSettings(), tmp_path).default_sources == (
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
    assert lookup_config(DeadwaxSettings(sources=[]), tmp_path).default_sources == ()


async def test_real_client_runs_offline_over_a_mock_transport(tmp_path: Path) -> None:
    def not_found(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "Not Found"})

    config = lookup_config(DeadwaxSettings(sources=["musicbrainz"], cache_enabled=False), tmp_path)
    async with Deadwax(config, transport=httpx.MockTransport(not_found)) as client:
        assert await DeadwaxCatalog(client).candidate("Nobody", "Nothing") is None


async def test_open_catalog_opens_one_client(tmp_path: Path) -> None:
    async with open_catalog(DeadwaxSettings(cache_enabled=False), tmp_path) as opened:
        assert isinstance(opened.client, Deadwax)


async def test_deep_catalog_enables_nts_and_widens_cover_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Request, tuple[str, ...] | None]] = []
    response = dossier()

    async def lookup(
        _client: Deadwax, request: Request, *, include: tuple[str, ...] | None = None
    ) -> Dossier:
        calls.append((request, include))
        return response

    monkeypatch.setattr(Deadwax, "lookup", lookup)
    async with open_catalog(
        DeadwaxSettings(sources=["musicbrainz"]), tmp_path, MemoryCache()
    ) as catalog:
        await catalog.reference("Radiohead", "Reckoner")
        await catalog.reference("Radiohead", "Reckoner", profile="deep")
        await catalog.reference("Radiohead", "Reckoner", profile="deep")
        await catalog.reference("Radiohead", "Reckoner", profile="deep_covers")
        with run_reuse(None, refresh=True, hit=lambda _: None):
            await catalog.explore(
                CatalogEntity(CatalogEntityType.ARTIST, "Radiohead"), profile="deep"
            )

    assert len(calls) == 4
    assert calls[0][1] is None
    assert all(sources == ("musicbrainz", "nts") for _, sources in calls[1:])
    profiles = [
        {limit.kind: limit.per_source for limit in request.relations or ()} for request, _ in calls
    ]
    assert RelationKind.CO_PLAYED not in profiles[0]
    assert {
        RelationKind.CO_PLAYED,
        RelationKind.BROADCAST,
        RelationKind.MIX,
        RelationKind.COMPILATION,
        RelationKind.ALIAS,
    } <= profiles[1].keys()
    assert profiles[2][RelationKind.COVERED_BY] > profiles[1][RelationKind.COVERED_BY]
