from dataclasses import dataclass, field
from uuid import UUID

from mixhound.services.audio_features import AudioFeatures


@dataclass
class ReferenceFacts:
    """What the server learned about one reference before research."""

    mbid: str | None = None
    artist_mbids: tuple[str, ...] = ()
    tags: list[str] = field(default_factory=list)
    audio: AudioFeatures | None = None
    # The catalog page whose preview clip measured the reference.
    preview_url: str | None = None


@dataclass
class Preparation:
    """Facts about every reference and the candidate pool for the research."""

    facts: dict[UUID, ReferenceFacts] = field(default_factory=dict)
    pool: list[dict[str, object]] = field(default_factory=list)
    sparse: bool = False


def lead_artists(pool: list[dict[str, object]]) -> list[str]:
    """The distinct artist names of a candidate pool."""
    return list(dict.fromkeys(str(lead["artist"]) for lead in pool if lead.get("artist")))


def compact_lead(item: dict[str, object]) -> str:
    """Render one structured lead for a model."""
    title = item.get("title")
    if "score" not in item:
        url = item.get("url")
        return f"{item['artist']} — {title or '(artist)'}; {item['via']}" + (
            f"; {url}" if url else ""
        )
    name = f"{item['artist']} — {title}" if title else f"{item['artist']} (artist)"
    score = item.get("score")
    ranking = f" · {score:.2f}" if isinstance(score, float) else ""
    return f"{name}{ranking} · {item['via']}"
