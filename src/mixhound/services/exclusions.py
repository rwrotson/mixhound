from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from mixhound.models.domain import DiscoveryTrack
from mixhound.services.identity import recording_key, recording_title_and_version


def history_key(artist: str, title: str, version: str | None = None) -> str:
    """Identify the same performance with or without cover attribution."""
    title, version = recording_title_and_version(title, version)
    return recording_key(artist, title, qualifier=version)


def metadata_key(track: DiscoveryTrack) -> str:
    """Return the metadata identity key of a result."""
    return recording_key(track.artist, track.title, qualifier=track.version_qualifier)


def identifier_keys(external_id: str | None, isrc: str | None) -> set[str]:
    """Return normalized stable recording identifiers when known."""
    keys = set()
    if external_id and external_id.strip():
        keys.add(f"external:{external_id.strip().casefold()}")
    if isrc and isrc.strip():
        keys.add(f"isrc:{isrc.strip().casefold()}")
    return keys


def identity_keys(track: DiscoveryTrack) -> set[str]:
    """Return the recording's metadata key and its stable identifiers."""
    return {
        history_key(track.artist, track.title, track.version_qualifier),
        *identifier_keys(track.external_recording_id, track.isrc),
    }


def artist_recordings(
    tracks: Iterable[DiscoveryTrack], artists: Callable[[DiscoveryTrack], set[str]]
) -> dict[str, list[set[str]]]:
    """Index a performer's prior recordings by their identities."""
    index: dict[str, list[set[str]]] = {}
    for track in tracks:
        keys = identity_keys(track)
        for artist in artists(track):
            index.setdefault(artist, []).append(keys)
    return index


@dataclass(frozen=True)
class Exclusions:
    """History-derived keys a new recommendation must not repeat."""

    prior_keys: frozenset[str] = frozenset()
    upgrade_keys: frozenset[str] = frozenset()
    prior_identifiers: frozenset[str] = frozenset()

    prior_artist_recordings: dict[str, list[set[str]]] = field(default_factory=dict)
    prior_urls: dict[str, frozenset[str]] = field(default_factory=dict)

    def blocks(self, keys: set[str]) -> bool:
        """Check history while permitting an unverified lead to advance once."""
        return bool((keys & self.prior_keys | keys & self.prior_identifiers) - self.upgrade_keys)

    def blocks_artist(
        self, artist: str, keys: set[str], recordings: dict[str, list[set[str]]] | None = None
    ) -> bool:
        """Allow a lead to advance if it is the performer's only previous recording."""
        index = self.prior_artist_recordings if recordings is None else recordings
        if artist not in index:
            return False
        return not keys & self.upgrade_keys or any(
            keys.isdisjoint(previous) for previous in index[artist]
        )

    def is_upgrade(self, track: DiscoveryTrack) -> bool:
        """Whether the recording may only return as a verified result."""
        return bool(identity_keys(track) & self.upgrade_keys)


NO_EXCLUSIONS = Exclusions()
