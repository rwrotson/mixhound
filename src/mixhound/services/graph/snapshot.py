from collections import defaultdict, deque
from dataclasses import dataclass
from uuid import UUID

from pydantic import Field

from mixhound.models.domain import Record
from mixhound.services.audio_features import AudioFeatures
from mixhound.services.graph.build import (
    FAN_OUT,
    MAX_NODES,
    RECORDING,
    connects,
    entity_ids,
    lookup_key,
)
from mixhound.services.graph.model import Evidence, Graph, Node
from mixhound.services.ports import CatalogEntity, CatalogSource

# Reserve room for fresh lookups and their neighbors in the working graph.
RESTORED_NODES = MAX_NODES // 2
RESTORED_NEIGHBORS = FAN_OUT // 2
DERIVED_EVIDENCE = "text:aggregate"


@dataclass(frozen=True)
class StoredNode:
    """An observed entity and its reusable attributes."""

    entity: CatalogEntity
    listeners: float | None = None
    audio: AudioFeatures | None = None
    confirmed: bool = False
    sources: tuple[CatalogSource, ...] = ()

    @classmethod
    def observed(cls, node: Node) -> StoredNode:
        """Copy attributes that are independent of the current run."""
        return cls(node.entity, node.listeners, node.audio, node.confirmed, node.sources)

    def with_observation(self, other: StoredNode) -> StoredNode:
        """Keep known attributes when the newer observation omits them."""
        return StoredNode(
            other.entity,
            other.listeners if other.listeners is not None else self.listeners,
            other.audio or self.audio,
            self.confirmed or other.confirmed,
            tuple(dict.fromkeys((*self.sources, *other.sources))),
        )

    def working_node(self) -> Node:
        """Copy the observation into a new working graph."""
        return Node(
            self.entity,
            self.listeners,
            self.audio,
            confirmed=self.confirmed,
            sources=self.sources,
        )


@dataclass(frozen=True)
class StoredEdge:
    """A directed edge and its original supporting observations."""

    left: str
    kind: str
    right: str
    evidence: tuple[Evidence, ...]

    @property
    def key(self) -> tuple[str, str, str]:
        """Identify the edge independently of its evidence."""
        return self.left, self.kind, self.right


class GraphSnapshot(Record):
    """Persistent observations and the published runs already imported."""

    nodes: dict[str, StoredNode] = Field(default_factory=dict)
    edges: list[StoredEdge] = Field(default_factory=list)
    catalog_neighbors: dict[str, set[str]] = Field(default_factory=dict)
    published_runs: set[UUID] = Field(default_factory=set)

    def merge(self, graph: Graph) -> None:
        """Union observed facts and promote provisional identities resolved by the run."""
        aliases = {
            key: target
            for key in graph.aliases
            if (target := _resolved(key, graph.aliases)) in graph.nodes and key != target
        }
        self._merge_nodes(graph, aliases)
        self._merge_edges(graph, aliases)
        catalog_neighbors: dict[str, set[str]] = defaultdict(set)
        for index in (self.catalog_neighbors, graph.catalog_neighbors):
            for key, values in index.items():
                catalog_neighbors[aliases.get(key, key)].update(values)
        self.catalog_neighbors = dict(catalog_neighbors)

    def _merge_nodes(self, graph: Graph, aliases: dict[str, str]) -> None:
        for key in aliases.keys() & self.nodes.keys():
            target = aliases[key]
            retired = self.nodes.pop(key)
            self.nodes[target] = retired.with_observation(self.nodes.get(target, retired))
        for key, node in graph.nodes.items():
            seen = StoredNode.observed(node)
            self.nodes[key] = self.nodes.get(key, seen).with_observation(seen)

    def _merge_edges(self, graph: Graph, aliases: dict[str, str]) -> None:
        edges: dict[tuple[str, str, str], set[Evidence]] = defaultdict(set)
        for edge in self.edges:
            key = aliases.get(edge.left, edge.left), edge.kind, aliases.get(edge.right, edge.right)
            edges[key].update(edge.evidence)
        for (left, kind, right), evidence in graph.edges.items():
            edges[left, kind, right].update(
                item for item in evidence if item.kind != DERIVED_EVIDENCE
            )
        self.edges = [
            StoredEdge(left, kind, right, tuple(sorted(evidence, key=repr)))
            for (left, kind, right), evidence in sorted(edges.items())
            if left != right and evidence
        ]

    def restore(self, graph: Graph, pending: dict[str, str]) -> set[str]:
        """Load the neighborhood of current references with room for new observations."""
        roots = self._roots(graph, pending)
        for ref, saved in roots.items():
            current = pending[ref]
            if current != saved:
                graph.nodes.pop(current)
            graph.nodes[saved] = self.nodes[saved].working_node()
            pending[ref] = saved

        seen = self._restore_neighbors(graph, list(dict.fromkeys(roots.values())))
        graph.catalog_neighbors.update(
            {key: set(self.catalog_neighbors[key]) for key in seen & self.catalog_neighbors.keys()}
        )
        return set(roots)

    def restore_identity(self, graph: Graph, entity: CatalogEntity) -> None:
        """Load observations for a reference resolved to a catalog identity."""
        ids = set(entity_ids(entity))
        if not ids:
            return
        keys = [
            key
            for key, node in self.nodes.items()
            if node.entity.kind is entity.kind and ids.intersection(entity_ids(node.entity))
        ]
        if len(keys) == 1 and keys[0] not in graph.nodes and len(graph.nodes) < RESTORED_NODES:
            key = keys[0]
            graph.nodes[key] = self.nodes[key].working_node()
            seen = self._restore_neighbors(graph, [key])
            for saved in seen & self.catalog_neighbors.keys():
                graph.catalog_neighbors.setdefault(saved, set()).update(
                    self.catalog_neighbors[saved]
                )

    def _restore_neighbors(self, graph: Graph, roots: list[str]) -> set[str]:
        adjacent: dict[str, list[StoredEdge]] = defaultdict(list)
        for edge in self.edges:
            adjacent[edge.left].append(edge)
            adjacent[edge.right].append(edge)
        queue = deque(roots)
        seen = set(queue)
        while queue:
            key = queue.popleft()
            for edge in sorted(adjacent[key], key=lambda item: _edge_order(item, key)):
                other = edge.right if edge.left == key else edge.left
                neighbors = graph.neighbors.get(edge.left, set())
                if edge.right not in neighbors and len(neighbors) >= RESTORED_NEIGHBORS:
                    continue
                if other not in seen:
                    if not self._restore_node(graph, other):
                        continue
                    seen.add(other)
                    queue.append(other)
                for evidence in edge.evidence:
                    connects(graph, edge.left, edge.right, edge.kind, evidence)
        return seen

    def _restore_node(self, graph: Graph, key: str) -> bool:
        if key in graph.nodes:
            return True
        if len(graph.nodes) >= RESTORED_NODES or key not in self.nodes:
            return False
        graph.nodes[key] = self.nodes[key].working_node()
        return True

    def _roots(self, graph: Graph, pending: dict[str, str]) -> dict[str, str]:
        by_name: dict[str, list[str]] = defaultdict(list)
        published = {edge.left for edge in self.edges if edge.kind == "discovered"}
        for key, node in self.nodes.items():
            if node.entity.kind is RECORDING and (
                node.confirmed or key in self.catalog_neighbors or key in published
            ):
                by_name[recording_identity(node.entity)].append(key)
        roots: dict[str, str] = {}
        for ref, current in pending.items():
            entity = graph.nodes[current].entity
            matches = by_name[recording_identity(entity)]
            if current in self.nodes:
                roots[ref] = current
            elif len(matches) == 1:
                roots[ref] = matches[0]
        return roots


def recording_identity(entity: CatalogEntity) -> str:
    """Compare complete recording names, including any version in the title."""
    return lookup_key(
        CatalogEntity(RECORDING, entity.name, artist=entity.artist, version=entity.version)
    )


def _edge_order(edge: StoredEdge, key: str) -> tuple[bool, bool, bool, tuple[str, str, str]]:
    return edge.kind == "tag", edge.kind == "discovered", edge.left != key, edge.key


def _resolved(key: str, aliases: dict[str, str]) -> str:
    seen: set[str] = set()
    while key in aliases and key not in seen:
        seen.add(key)
        key = aliases[key]
    return key
