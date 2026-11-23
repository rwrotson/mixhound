from dataclasses import dataclass, field

from mixhound.services.audio_features import AudioFeatures
from mixhound.services.ports import CatalogEntity, CatalogSimilarity, CatalogSource

MIN_CATALOG_NEIGHBORS = 3


@dataclass(frozen=True)
class Evidence:
    """The original catalog assertion or quoted description behind an edge."""

    kind: str
    scope: str
    sources: tuple[CatalogSource, ...]
    note: str | None = None
    similarity: tuple[CatalogSimilarity, ...] = ()


@dataclass
class Node:
    """A resolved entity and the attributes available for ranking."""

    entity: CatalogEntity
    listeners: float | None = None
    audio: AudioFeatures | None = None


@dataclass(frozen=True)
class Seed:
    """A recording from which rank is distributed."""

    key: str
    reference_id: str
    priority: int
    negative: bool
    confirmed: bool = False


@dataclass
class Graph:
    """Run-local nodes and sourced edges, with stable admission limits."""

    nodes: dict[str, Node] = field(default_factory=dict)
    edges: dict[tuple[str, str, str], set[Evidence]] = field(default_factory=dict)
    seeds: dict[str, Seed] = field(default_factory=dict)
    neighbors: dict[str, set[str]] = field(default_factory=dict)
    catalog_neighbors: dict[str, set[str]] = field(default_factory=dict)

    @property
    def sparse(self) -> bool:
        """Whether a confirmed positive seed has fewer than three direct catalog neighbors."""
        return any(
            seed.confirmed
            and not seed.negative
            and len(self.catalog_neighbors.get(seed.key, ())) < MIN_CATALOG_NEIGHBORS
            for seed in self.seeds.values()
        )
