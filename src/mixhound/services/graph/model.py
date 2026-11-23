from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID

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
    run_id: UUID | None = None
    strategy: str | None = None
    confidence: Literal["low", "medium", "high"] | None = None


@dataclass
class Node:
    """A resolved entity and the attributes available for ranking."""

    entity: CatalogEntity
    listeners: float | None = None
    audio: AudioFeatures | None = None
    handle: str | None = None
    confirmed: bool = False
    sources: tuple[CatalogSource, ...] = ()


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
    handles: dict[str, str] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)
    feedback_weights: dict[str, float] = field(default_factory=dict)

    def handle(self, key: str) -> str:
        """Return the short run-local handle of an existing node."""
        node = self.nodes[key]
        if node.handle is None:
            node.handle = f"g{len(self.handles) + 1}"
            self.handles[node.handle] = key
        return node.handle

    def resolve(self, node: str) -> str | None:
        """Resolve a published handle or the ID of an activated reference."""
        if not node.startswith("avoid:") and (seed := self.seeds.get(node)):
            return seed.key
        return self.handles.get(node)

    @property
    def sparse(self) -> bool:
        """Whether a confirmed positive seed has fewer than three direct catalog neighbors."""
        return any(
            seed.confirmed
            and not seed.negative
            and len(self.catalog_neighbors.get(seed.key, ())) < MIN_CATALOG_NEIGHBORS
            for seed in self.seeds.values()
        )
