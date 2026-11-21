from collections.abc import Sequence
from dataclasses import dataclass

from mixhound.services.identity import canonical_name, normalize


@dataclass(frozen=True)
class DepthBudget:
    """What depth sets; the research time and spending cap are separate run settings."""

    candidates: int
    pool: int  # Server-found leads offered to the research.
    # Model requests one research agent may make; V1 had only time and cost limits.
    requests: int
    # Web searches and page fetches before the research is told it may finish.
    searches: int


DEPTH_BUDGETS = {
    "quick": DepthBudget(candidates=20, pool=15, requests=50, searches=8),
    "standard": DepthBudget(candidates=60, pool=40, requests=100, searches=15),
    "deep": DepthBudget(candidates=120, pool=80, requests=170, searches=25),
}
# Model requests of a helper call: the profile pass and the listening-link search.
HELPER_REQUESTS = 25
# A research may finish with this many times its target noted, mostly by distinct artists.
FINISH_SHARE = 1.5
FINISH_ARTIST_SHARE = 0.7


def may_finish(artists: Sequence[str], target: int, searches: int, min_searches: int) -> bool:
    """Whether the noted candidates' `artists` are plentiful and varied enough to answer."""
    if target <= 0 or len(artists) < FINISH_SHARE * target or searches < min_searches:
        return False
    distinct = {normalize(canonical_name(artist)) for artist in artists}
    return len(distinct) >= FINISH_ARTIST_SHARE * len(artists)
