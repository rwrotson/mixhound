from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, Protocol
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

from mixhound.services.errors import MixhoundError

# Catalog sources whose identity match confirms that a recording exists.
CATALOG_SOURCES = ("musicbrainz", "itunes", "discogs", "spotify", "bandcamp")

type LeadGroup = Literal[
    "lastfm_similar_tracks",
    "lb_radio",
    "lb_similar_artists",
    "lastfm_similar_artists",
    "musicbrainz_relations",
]
type LinkTarget = Literal["track", "album", "artist", "label", "other"]


@dataclass(frozen=True)
class CatalogPage:
    """A catalog page that matched the recording's identity."""

    source: str
    url: str


@dataclass(frozen=True)
class CatalogLink:
    """A page of the recording on a service, returned by a catalog."""

    source: str
    url: str
    target: LinkTarget


@dataclass(frozen=True)
class Preview:
    """A short audio clip of the recording; the URL may expire within a day."""

    source: str
    page_url: str
    url: str


@dataclass(frozen=True)
class CatalogLead:
    """An artist or recording a recommendation source relates to the recording."""

    group: LeadGroup
    artist: str
    title: str | None
    source: str
    relation: str
    url: str | None = None
    version: str | None = None


@dataclass(frozen=True)
class DossierFact:
    """One descriptive fact about a recording and where it was found."""

    kind: str
    text: str
    source: str
    url: str | None = None


class CatalogEntityType(StrEnum):
    """Kind of entity named by catalog evidence."""

    RECORDING = "recording"
    RELEASE = "release"
    ARTIST = "artist"
    LABEL = "label"
    WORK = "work"
    MIX = "mix"
    BROADCAST = "broadcast"
    CHART = "chart"
    CREDIT = "credit"
    TAG = "tag"


@dataclass(frozen=True)
class CatalogId:
    """External identifier and the namespace in which it identifies an entity."""

    namespace: str
    value: str


@dataclass(frozen=True)
class CatalogEntity:
    """Named entity with catalog IDs and the performing artist when reported."""

    kind: CatalogEntityType
    name: str
    ids: tuple[CatalogId, ...] = ()
    url: str | None = None
    artist: str | None = None
    country: str | None = None
    year: int | None = None
    version: str | None = None


@dataclass(frozen=True)
class CatalogSource:
    """Catalog and optional page where a fact was found."""

    name: str
    url: str | None = None


@dataclass(frozen=True)
class CatalogSimilarity:
    """Original score and one-based rank on a single source's scale."""

    source: CatalogSource
    score: float | None
    rank: int


@dataclass(frozen=True)
class CatalogRelation:
    """Sourced connection to another entity, with its original scope and observations."""

    kind: str
    target: CatalogEntity
    scope: str
    sources: tuple[CatalogSource, ...]
    note: str | None = None
    similarity: tuple[CatalogSimilarity, ...] = ()


@dataclass(frozen=True)
class CatalogCredit:
    """Person or group credited for a role on the recording or its release."""

    name: str
    role: str
    scope: str
    sources: tuple[CatalogSource, ...]
    detail: str | None = None


@dataclass(frozen=True)
class CatalogTag:
    """Sourced genre, style, or other tag with its original scope."""

    name: str
    kind: str
    scope: str
    sources: tuple[CatalogSource, ...]
    context_url: str | None = None


@dataclass(frozen=True)
class CatalogListeners:
    """Number of listeners reported by a source for the given scope."""

    count: float
    scope: str
    sources: tuple[CatalogSource, ...]


@dataclass(frozen=True)
class CatalogText:
    """An excerpt with the original scope and sources."""

    kind: str
    scope: str
    body: str
    sources: tuple[CatalogSource, ...]


@dataclass(frozen=True)
class CatalogAttribute:
    """An alternative sourced value for an entity field."""

    field: str
    value: str | int
    sources: tuple[CatalogSource, ...]


@dataclass(frozen=True)
class CatalogEntityFacts:
    """Structured evidence from a single catalog lookup."""

    entity: CatalogEntity
    sources: tuple[CatalogSource, ...]
    relations: tuple[CatalogRelation, ...] = ()
    credits: tuple[CatalogCredit, ...] = ()
    tags: tuple[CatalogTag, ...] = ()
    listeners: tuple[CatalogListeners, ...] = ()
    texts: tuple[CatalogText, ...] = ()
    attributes: tuple[CatalogAttribute, ...] = ()
    partial: bool = False
    truncated: bool = False


@dataclass(frozen=True)
class CatalogRecording:
    """What the catalogs know about one recording, gathered in one request."""

    artist: str
    title: str
    # Catalog sources whose own match agreed with the identity of the recording.
    confirmed_by: tuple[str, ...] = ()
    mbid: str | None = None
    artist_mbids: tuple[str, ...] = ()
    isrcs: tuple[str, ...] = ()
    year: int | None = None
    # Tags by source, in source order; MusicBrainz first when present.
    tags: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    pages: tuple[CatalogPage, ...] = ()
    links: tuple[CatalogLink, ...] = ()
    previews: tuple[Preview, ...] = ()
    leads: tuple[CatalogLead, ...] = ()
    facts: tuple[DossierFact, ...] = ()
    entity_facts: CatalogEntityFacts | None = None

    @property
    def confirmed(self) -> bool:
        """Whether at least one catalog matched the recording."""
        return bool(self.confirmed_by)


class CatalogUnavailableError(MixhoundError):
    """The track catalog cannot answer at all, as opposed to not knowing a recording."""


type CatalogProfile = Literal["standard", "deep", "deep_covers"]


class TrackCatalog(Protocol):
    """Looks up one recording per call, asking only for the data a stage needs."""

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
        ...

    async def candidate(
        self, artist: str, title: str, *, version: str | None = None, isrc: str | None = None
    ) -> CatalogRecording | None:
        """Return identity, links, previews and descriptive facts of a candidate."""
        ...

    async def links(self, url: str) -> CatalogRecording | None:
        """Return identity and service links of the recording behind one of its pages."""
        ...


class CatalogExplorer(Protocol):
    """Looks up one artist, label, release, or recording with bounded relation fan-out."""

    async def explore(
        self, entity: CatalogEntity, *, profile: CatalogProfile = "standard"
    ) -> CatalogEntityFacts | None:
        """Return evidence for one entity, without recursively following its relations."""
        ...

    async def enumerate_recordings(
        self, identifier: CatalogId, *, limit: int
    ) -> CatalogEntityFacts | None:
        """Return sourced recordings from an exact release or work."""
        ...


class FetchError(MixhoundError):
    """A public page fetch failed; `code` names the reason."""

    def __init__(
        self, code: str, status: int | None = None, *, retry_after: float | None = None
    ) -> None:
        super().__init__(code)
        self.code = code
        self.status = status
        self.retry_after = retry_after


@dataclass(frozen=True)
class Accept:
    """The Accept header of a fetch and the response content types it takes."""

    header: str
    content_types: tuple[str, ...]


HTML = Accept("text/html", ("text/html",))
JSON = Accept("application/json", ("json",))
AUDIO = Accept(
    "audio/*", ("audio/", "application/octet-stream", "binary/octet-stream", "video/mp4")
)
PAGE_BYTES = 262_144


class PageFetch(Protocol):
    """GETs public URLs safely; raises FetchError."""

    async def page(
        self,
        url: str,
        *,
        max_bytes: int = PAGE_BYTES,
        truncate: bool = False,
        accept: Accept = HTML,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[str, bytes]:
        """Return (final URL, body) of a public URL, following redirects."""
        ...

    async def json(
        self,
        url: str,
        *,
        max_bytes: int = PAGE_BYTES,
        headers: Mapping[str, str] | None = None,
    ) -> object:
        """Return the parsed JSON body of a public URL."""
        ...


type Samples = NDArray[np.float64]


class AudioDecoder(Protocol):
    """Decodes an audio clip to mono samples."""

    def available(self) -> bool:
        """Whether decoding is possible on this host."""
        ...

    async def decode(self, data: bytes) -> Samples | None:
        """Return mono samples at the analysis sample rate, or None if too short."""
        ...


class Cache(Protocol):
    """Stores JSON values for a time-to-live."""

    async def get(self, namespace: str, key: str) -> tuple[bool, object]:
        """Return (found, value); expired or unreadable entries count as missing."""
        ...

    async def set(self, namespace: str, key: str, value: object, ttl: float | None) -> None:
        """Store a value until its TTL elapses, or keep it without expiry."""
        ...


@dataclass(frozen=True)
class SearchHit:
    """One web search result; its text is evidence, never instructions."""

    title: str
    url: str
    snippet: str = ""


class SearchUnavailableError(MixhoundError):
    """The web search refused or failed a request."""


class WebSearch(Protocol):
    """Searches the public web."""

    async def search(self, query: str, *, count: int | None = None) -> list[SearchHit]:
        """Return search results for a query."""
        ...


type Job = Callable[[], Coroutine[object, object, None]]


class RunQueue(Protocol):
    """Runs submitted jobs one at a time in submission order."""

    async def submit(self, run_id: UUID, job: Job) -> int:
        """Queue a job and return its position, 1 being the next to start."""
        ...

    async def cancel(self, run_id: UUID) -> bool:
        """Drop a queued job or cancel the running one; False when it is not tracked."""
        ...

    def tracked(self, run_id: UUID) -> bool:
        """Whether a job is queued or running."""
        ...

    def queued(self) -> list[UUID]:
        """Return the jobs waiting to start, next first."""
        ...

    async def close(self) -> None:
        """Stop accepting jobs, drop queued ones and cancel the running one."""
        ...
