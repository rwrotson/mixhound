from dataclasses import dataclass

from mixhound.models.domain import DiscoveryTrack
from mixhound.services.identity import recording_key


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
    return {metadata_key(track), *identifier_keys(track.external_recording_id, track.isrc)}


@dataclass(frozen=True)
class Exclusions:
    """History-derived keys a new recommendation must not repeat."""

    prior_keys: frozenset[str] = frozenset()
    prior_artists: frozenset[str] = frozenset()
    upgrade_keys: frozenset[str] = frozenset()
    prior_identifiers: frozenset[str] = frozenset()

    def blocks(self, keys: set[str]) -> bool:
        """Check history while permitting an unverified lead to advance once."""
        return bool((keys & self.prior_keys | keys & self.prior_identifiers) - self.upgrade_keys)

    def is_upgrade(self, track: DiscoveryTrack) -> bool:
        """Whether the recording may only return as a verified result."""
        return bool(identity_keys(track) & self.upgrade_keys)


NO_EXCLUSIONS = Exclusions()
