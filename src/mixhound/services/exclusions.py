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


@dataclass(frozen=True)
class Exclusions:
    """History-derived keys a new recommendation must not repeat."""

    prior_keys: frozenset[str] = frozenset()
    prior_artists: frozenset[str] = frozenset()
    upgrade_keys: frozenset[str] = frozenset()
    prior_identifiers: frozenset[str] = frozenset()

    prior_urls: dict[str, frozenset[str]] = field(default_factory=dict)

    def was_shown(self, keys: set[str]) -> bool:
        """Check whether any identity was shown in the run history."""
        return bool(keys & (self.prior_keys | self.prior_identifiers))

    def blocks(self, keys: set[str]) -> bool:
        """Check history while permitting an unverified lead to advance once."""
        return bool((keys & self.prior_keys | keys & self.prior_identifiers) - self.upgrade_keys)

    def is_upgrade(self, track: DiscoveryTrack) -> bool:
        """Whether the recording may only return as a verified result."""
        return bool(identity_keys(track) & self.upgrade_keys)


NO_EXCLUSIONS = Exclusions()
