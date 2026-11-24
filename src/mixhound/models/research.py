from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from mixhound.models.domain import SonicProfile

type Confidence = Literal["low", "medium", "high"]


class ResearchSource(BaseModel):
    """A source as the research agent reports it."""

    url: str = Field(description="A URL you opened or saw in results; never invented")
    claim: str = Field(description="What this page supports; for a sound source, what it describes")
    target_type: Literal["track", "album", "artist", "review", "other"] = Field(
        description="What the page really is"
    )
    cover_quote: str | None = Field(
        default=None,
        description="Up to 500 verbatim characters linking this recording to its original work",
    )
    sonic_excerpt: str | None = Field(
        default=None,
        description="Up to 160 characters copied verbatim from the page for this sonic claim",
    )


class CoverQuote(BaseModel):
    """A source excerpt observed by the server and the attribution it may support."""

    candidate_id: UUID
    artist: str
    title: str
    original_artist: str
    original_title: str
    quote: str
    source_url: str
    page_title: str | None = None


class CoverQuoteVerdicts(BaseModel):
    """Candidates whose exact cover attribution is supported by their quote."""

    confirmed: list[UUID]


class ResearchPath(BaseModel):
    """A discovery path as the research agent reports it."""

    strategy: str = Field(description="A short strategy name")
    explanation: str = Field(description="The concrete connection, never why it sounds similar")
    source_url: str | None


class ResearchCandidate(BaseModel):
    """One candidate as the research agent reports it: identity, claims, and URLs only.

    Reachability, identity confirmation, playback, and the verified/unverified decision are
    established by the server, so the model is never asked for them.
    """

    artist: str = Field(description="As the release credits it, in the original script")
    title: str = Field(description="As the release credits it, in the original script")
    artist_alt: str | None = Field(description="Transliteration or translation, otherwise null")
    title_alt: str | None = Field(description="Transliteration or translation, otherwise null")
    album: str | None
    year: int | None
    version_qualifier: str | None
    original_artist: str | None = Field(description="The original artist of a cover")
    original_title: str | None = Field(description="The original title of a cover")
    genres: list[str]
    similarity_score: int | None = Field(ge=0, le=100)
    confidence: Confidence
    researched: bool = Field(description="False for a recording seen in passing, not studied")
    similarities: list[str] = Field(description="Sonic reasons only")
    differences: list[str] = Field(description="Sonic differences and unknowns")
    closest_reference_ids: list[str] = Field(description="Only IDs from `references`")
    discovery_paths: list[ResearchPath] = Field(description="How you found it, not why it fits")
    sources: list[ResearchSource] = Field(
        description="One entry per URL, including the source that describes the sound"
    )
    listening_urls: list[str] = Field(
        description="Track pages you came across; don't search for them, the server does"
    )


class ScoreChange(BaseModel):
    """A correction to one candidate note, named by its number."""

    note: int
    similarity_score: int | None = Field(default=None, ge=0, le=100)
    confidence: Confidence | None = None
    # Removes the note: the recording does not exist as named or does not fit after all.
    drop: bool = False


class ResearchSummary(BaseModel):
    """The research agent's final answer; its candidates are the notes it recorded."""

    sonic_profile: SonicProfile
    # Two or three sentences on what was found and where.
    summary: str
    changes: list[ScoreChange] = Field(default_factory=list)


class ResearchOutput(BaseModel):
    """A research's candidates, assembled by the server from the notes and the summary."""

    sonic_profile: SonicProfile
    candidates: list[ResearchCandidate]


class FoundLink(BaseModel):
    """A track page found by the link follow-up."""

    artist: str
    title: str
    url: str


class LinkSearchOutput(BaseModel):
    """The listening-link follow-up's structured answer."""

    links: list[FoundLink]


class PageMention(BaseModel):
    """An artist or recording a page relates to the focus, with the page's own words."""

    artist: str
    title: str | None = None
    # How the page relates it: "played after Duster", "remix of", "compared to", ...
    relation: str = Field(description="How the page relates it to the focus, in a few words")
    quote: str = Field(description="Exact words copied from the page, at most 160 characters")


class PageDigest(BaseModel):
    """A long page condensed by the helper model; the server checks every quote."""

    gist: list[str] = Field(description="Two or three short lines on what the page is and says")
    mentions: list[PageMention]
