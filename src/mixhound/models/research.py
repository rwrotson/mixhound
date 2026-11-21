from typing import Literal

from pydantic import BaseModel, Field

from mixhound.models.domain import SonicProfile

type Confidence = Literal["low", "medium", "high"]


class ResearchSource(BaseModel):
    """A source as the research agent reports it."""

    url: str
    claim: str
    target_type: Literal["track", "album", "artist", "review", "other"]


class ResearchPath(BaseModel):
    """A discovery path as the research agent reports it."""

    strategy: str
    explanation: str
    source_url: str | None


class ResearchCandidate(BaseModel):
    """One candidate as the research agent reports it: identity, claims, and URLs only.

    Reachability, identity confirmation, playback, and the verified/unverified decision are
    established by the server, so the model is never asked for them.
    """

    artist: str
    title: str
    artist_alt: str | None
    title_alt: str | None
    album: str | None
    year: int | None
    version_qualifier: str | None
    original_artist: str | None
    original_title: str | None
    genres: list[str]
    similarity_score: int | None = Field(ge=0, le=100)
    confidence: Confidence
    # False for a real recording seen in passing (a search result, a track list) and returned
    # without its own research.
    researched: bool
    similarities: list[str]
    differences: list[str]
    closest_reference_ids: list[str]
    discovery_paths: list[ResearchPath]
    sources: list[ResearchSource]
    listening_urls: list[str]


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
