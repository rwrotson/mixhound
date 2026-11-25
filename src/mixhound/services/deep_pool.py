import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from mixhound.models.investigation_research import Origin
from mixhound.models.research import ResearchCandidate
from mixhound.services.evidence import candidate_key
from mixhound.services.identity import WantedRecording, recording_key
from mixhound.services.pages import page_text_matches
from mixhound.services.ports import CatalogSource
from mixhound.services.reading import PageText

POOL_LIMIT = 300
BATCH_SIZE = 24
MAX_STEPS = 12
MAX_EXCERPT = 350
TRACK_SEPARATOR = re.compile(r"\s[-\u2013\u2014]\s")

DEEP_ROUTES = {
    "tracklists": (
        "Find radio episodes, mixes and compilations that contain a reference, then look for "
        "other recordings on those tracklists. Follow episode, series and curator links."
    ),
    "credits": (
        "Follow labels, sublabels, credited collaborators and aliases into other releases. "
        "Use exact credits and label catalogs to reach recordings."
    ),
    "sonic_traits": (
        "Find recordings through combinations of sonic traits across genres and languages. "
        "For cover requests, start with themed collections and performances of other "
        "compositions, then check each recording against the requested sound."
    ),
    "free_web": (
        "Explore the web freely. Choose your own queries, languages and domains. Follow new "
        "artists, curators, shows and scenes encountered on opened pages. Use search snippets "
        "to choose pages. Cite the opened page that names each recording in its discovery "
        "path and record concrete next steps as you find them."
    ),
}


@dataclass
class Discovery:
    """A recording and the evidence collected across routes."""

    artist: str
    title: str
    version: str | None
    origins: set[Origin] = field(default_factory=set)


@dataclass
class DeepPool:
    """One run's discoveries and next steps, with version-aware admission."""

    recordings: dict[str, Discovery] = field(default_factory=dict)
    steps: dict[str, list[tuple[str, str]]] = field(default_factory=dict)

    def _add(
        self, key: str, artist: str, title: str, version: str | None, origins: list[Origin]
    ) -> bool:
        if key not in self.recordings:
            if len(self.recordings) >= POOL_LIMIT:
                return False
            self.recordings[key] = Discovery(artist, title, version)
        self.recordings[key].origins.update(origins)
        return True

    def catalog(self, lead: Mapping[str, object], route: str) -> None:
        """Admit a named recording from a reference's catalog paths."""
        artist, title = lead.get("artist"), lead.get("title")
        if not isinstance(artist, str) or not isinstance(title, str):
            return
        ref, url, version = lead.get("reference_id"), lead.get("url"), lead.get("version")
        sources = lead.get("sources")
        urls = {url if isinstance(url, str) else None}
        if isinstance(sources, tuple):
            urls.update(source.url for source in sources if isinstance(source, CatalogSource))
        self._add(
            recording_key(artist, title, qualifier=version if isinstance(version, str) else None),
            artist,
            title,
            version if isinstance(version, str) else None,
            [
                Origin(
                    route,
                    (ref,) if isinstance(ref, str) else (),
                    source_url,
                )
                for source_url in urls
            ],
        )

    def candidate(
        self,
        route: str,
        candidate: ResearchCandidate,
        pages: Mapping[str, tuple[str, PageText]],
        references: set[str],
    ) -> ResearchCandidate | None:
        """Keep supported web paths and return the candidate admitted to the pool."""
        refs = tuple(ref for ref in candidate.closest_reference_ids if ref in references)
        wanted = WantedRecording(
            candidate.artist,
            candidate.title,
            candidate.version_qualifier,
            (candidate.artist_alt, candidate.title_alt),
        )
        opened = {url: (url, page) for url, page in pages.values()} | dict(pages)
        paths = []
        origins = []
        for path in candidate.discovery_paths:
            if path.strategy != "web" and route != "free_web":
                paths.append(path)
                continue
            entry = opened.get(path.source_url or "")
            if entry is None or (excerpt := recording_excerpt(entry[1], wanted)) is None:
                continue
            paths.append(path.model_copy(update={"source_url": entry[0], "strategy": "web"}))
            origins.append(Origin(route, refs, entry[0], excerpt))
        if route == "free_web" and not origins:
            return None
        if not self._add(
            candidate_key(candidate),
            candidate.artist,
            candidate.title,
            candidate.version_qualifier,
            origins or [Origin(route, refs, None)],
        ):
            return None
        return candidate.model_copy(
            update={"discovery_paths": paths, "closest_reference_ids": list(refs)}
        )

    def next_step(self, route: str, url: str, step: str) -> bool:
        """Save a bounded, distinct next step from an opened page."""
        steps = self.steps.setdefault(route, [])
        item = (url, step.strip()[:240])
        if not item[1] or item in steps or len(steps) >= MAX_STEPS:
            return False
        steps.append(item)
        return True


def recording_excerpt(page: PageText, wanted: WantedRecording) -> str | None:
    """Find a short observed excerpt that names the recording and its version."""
    lines = [line.strip() for line in page.text().splitlines() if line.strip()]
    for index, line in enumerate(lines):
        excerpt = line[:MAX_EXCERPT]
        if page_text_matches(excerpt, wanted, exact_version=True):
            return excerpt
        if (
            index
            and len(lines[index - 1]) + len(line) < MAX_EXCERPT
            and not TRACK_SEPARATOR.search(lines[index - 1])
            and not TRACK_SEPARATOR.search(line)
        ):
            excerpt = f"{lines[index - 1]}\n{line}"
            if page_text_matches(excerpt, wanted, exact_version=True):
                return excerpt
    return None
