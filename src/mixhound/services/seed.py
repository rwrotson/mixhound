import logging
from dataclasses import dataclass

from mixhound.models.domain import DiscoveryReference, DiscoveryRunInput
from mixhound.services.audio import AudioAnalyzer
from mixhound.services.audio_features import AudioFeatures
from mixhound.services.exclusions import Exclusions, history_key
from mixhound.services.identity import canonical_name, normalize, recording_key
from mixhound.services.ports import (
    CatalogExplorer,
    CatalogLead,
    CatalogProfile,
    CatalogRecording,
    CatalogUnavailableError,
    LeadGroup,
    TrackCatalog,
)
from mixhound.services.preparation import ReferenceFacts

log = logging.getLogger(__name__)

MAX_SEED_REFERENCES = 6
RELATIONS_PER_ARTIST = 6
MIN_REFERENCE_TAGS = 3
MAX_REFERENCE_TAGS = 8
MAX_SIMILAR_PER_ARTIST = 2
SIMILAR_TRACKS = 15
SIMILAR_ARTISTS = 8
RELATION_TYPES = {
    "member of band",
    "is person",
    "collaboration",
    "supporting musician",
    "subgroup",
    "founder",
    "artist rename",
    "vocal supporting musician",
    "instrumental supporting musician",
    "tribute",
    "producer",
}


def _group(recording: CatalogRecording, group: LeadGroup) -> list[CatalogLead]:
    return [lead for lead in recording.leads if lead.group == group]


def reference_leads(recording: CatalogRecording | None) -> list[list[CatalogLead]]:
    """Lead lists for one reference, one list per source and path, in V1 order."""
    if recording is None:
        return []
    groups = [_group(recording, "lastfm_similar_tracks")[:SIMILAR_TRACKS]]
    if recording.artist_mbids:
        groups.append(_group(recording, "lb_radio"))
        groups.append(_group(recording, "lb_similar_artists")[:SIMILAR_ARTISTS])
    else:
        groups.append(_group(recording, "lastfm_similar_artists")[:SIMILAR_ARTISTS])
    groups.append(
        [
            lead
            for lead in _group(recording, "musicbrainz_relations")
            if lead.relation in RELATION_TYPES
        ][:RELATIONS_PER_ARTIST],
    )
    return groups


def _tags(recording: CatalogRecording) -> list[str]:
    """MusicBrainz tags, topped up from Last.fm when there are too few."""
    tags = list(recording.tags.get("musicbrainz", ()))
    if len(tags) < MIN_REFERENCE_TAGS:
        tags += [tag for tag in recording.tags.get("lastfm", ()) if tag not in tags][
            : MAX_REFERENCE_TAGS - len(tags)
        ]
    return tags


@dataclass(frozen=True)
class ReferenceLookup:
    """One reference's facts and catalog answer; `catalog_down` reports a catalog outage."""

    facts: ReferenceFacts
    recording: CatalogRecording | None
    catalog_down: bool = False


class Seeder:
    """Look up references in the catalog and measure preview audio."""

    def __init__(
        self,
        catalog: TrackCatalog,
        audio: AudioAnalyzer | None,
        explorer: CatalogExplorer | None = None,
        sources: tuple[str, ...] = (),
    ) -> None:
        self.catalog = catalog
        self.audio = audio
        self.explorer = explorer
        self.sources = sources

    async def _reference_audio(
        self, recording: CatalogRecording | None, facts: ReferenceFacts
    ) -> AudioFeatures | None:
        """Measure a reference from the first catalog preview that decodes."""
        if self.audio is None or recording is None:
            return None
        for preview in recording.previews:
            found = await self.audio.url(preview.url, key=f"{preview.source}:{preview.page_url}")
            if found:
                facts.preview_url = preview.page_url
                return found
        return None

    async def lookup(
        self,
        reference: DiscoveryReference,
        *,
        catalog: bool = True,
        profile: CatalogProfile = "standard",
    ) -> ReferenceLookup:
        """Look one reference up and measure its audio; `catalog=False` skips a down catalog."""
        facts = ReferenceFacts()
        found: CatalogRecording | None = None
        down = False
        if catalog:
            try:
                found = await self.catalog.reference(
                    reference.artist,
                    reference.title,
                    version=reference.version_qualifier,
                    profile=profile,
                )
            except CatalogUnavailableError as error:
                log.warning("seed_catalog_unavailable error=%s", error)
                down = True
        if found:
            facts.mbid, facts.artist_mbids, facts.tags = (
                found.mbid,
                found.artist_mbids,
                _tags(found),
            )
        facts.audio = await self._reference_audio(found, facts)
        return ReferenceLookup(facts, found, down)


def seed_order(run_input: DiscoveryRunInput) -> list[DiscoveryReference]:
    """The non-neutral references, highest priority first."""
    return sorted(
        (item for item in run_input.references if item.polarity != "neutral"),
        key=lambda item: -item.priority,
    )


class LeadPool:
    """Leads accepted so far, and the rules that exclude a lead."""

    def __init__(self, run_input: DiscoveryRunInput, exclusions: Exclusions) -> None:
        settings = run_input.settings
        self.exclusions = exclusions
        self.reference_artists = {
            normalize(canonical_name(item.artist)) for item in run_input.references
        }
        self.reference_keys = {
            recording_key(item.artist, item.title, qualifier=item.version_qualifier)
            for item in run_input.references
        }
        self.excluded = {normalize(value) for value in settings.excluded_artists}
        if settings.exclude_reference_artists:
            self.excluded |= self.reference_artists
        self.no_repeat_artists = settings.exclude_previously_proposed_artists
        self.seen: set[str] = set()
        self.per_artist: dict[str, int] = {}
        self.leads: list[dict[str, object]] = []

    def interleave(
        self,
        seeds: list[tuple[DiscoveryReference, list[list[CatalogLead]]]],
        limit: int,
    ) -> list[dict[str, object]]:
        """Accept leads round-robin across references and sources up to `limit`; return new ones."""
        start = len(self.leads)
        queues = [
            (reference, list(group)) for reference, groups in seeds for group in groups if group
        ]
        # Round-robin: each queue contributes one accepted lead per round.
        while queues and len(self.leads) < limit:
            for reference, queue in list(queues):
                while queue and not self.accept(reference, queue.pop(0)):
                    pass
                if not queue:
                    queues.remove((reference, queue))
                if len(self.leads) >= limit:
                    break
        return self.leads[start:]

    def accept(self, reference: DiscoveryReference, item: CatalogLead) -> bool:
        """Add a lead unless it is excluded, repeated or over its artist's share."""
        artist = normalize(canonical_name(item.artist))
        key = (
            recording_key(item.artist, item.title, qualifier=item.version)
            if item.title
            else f"artist:{artist}"
        )
        identities = {history_key(item.artist, item.title, item.version)} if item.title else set()
        if (
            not artist
            or artist in self.excluded
            or key in self.seen
            or key in self.reference_keys
            or self.exclusions.blocks(identities)
            or (self.no_repeat_artists and self.exclusions.blocks_artist(artist, identities))
            or self.per_artist.get(artist, 0) >= MAX_SIMILAR_PER_ARTIST
            or (item.title is None and artist in self.reference_artists)
        ):
            return False
        self.seen.add(key)
        self.per_artist[artist] = self.per_artist.get(artist, 0) + 1
        self.leads.append(
            {
                "artist": item.artist,
                "title": item.title,
                "via": f"{item.source} {item.relation} of {reference.artist} — {reference.title}",
                "reference_id": str(reference.id),
                "url": item.url,
            },
        )
        if item.version:
            self.leads[-1]["version"] = item.version
        return True
