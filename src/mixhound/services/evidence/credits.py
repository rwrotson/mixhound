import re

from mixhound.models.domain import DiscoveryTrack
from mixhound.services.identity import fold

# Credit separators with explicit collaboration semantics. Leave band names such as
# "Belle and Sebastian" intact when there is no structured artist credit.
_COLLABORATION = re.compile(r"\s+(?:feat\.?|featuring|ft\.?|with|[\u00d7+&])\s+", re.IGNORECASE)


def credit_names(artist: str) -> set[str]:
    """Normalize the credited performer and explicitly listed collaborators."""
    return {name for part in _COLLABORATION.split(artist) if (name := fold(part))}


def performer_keys(track: DiscoveryTrack) -> set[str]:
    """Return names and confirmed identities used for diversity and history checks."""
    return {
        *credit_names(track.artist),
        *(fold(name) for name in track.artist_credits if fold(name)),
        *(f"mbid:{identifier.casefold()}" for identifier in track.artist_ids),
    }
