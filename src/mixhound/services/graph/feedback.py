from collections.abc import Mapping, Sequence

from mixhound.services.graph.build import RECORDING, entity_ids
from mixhound.services.graph.model import Graph
from mixhound.services.graph.snapshot import recording_identity
from mixhound.services.ports import CatalogEntity, CatalogId


def _feedback_ids(item: Mapping[str, object]) -> set[CatalogId]:
    ids: set[CatalogId] = set()
    mbid, isrc = item.get("external_recording_id"), item.get("isrc")
    if isinstance(mbid, str) and mbid.startswith("mbid:"):
        ids.add(CatalogId("musicbrainz_recording", mbid.removeprefix("mbid:")))
    if isinstance(isrc, str) and isrc:
        ids.add(CatalogId("isrc", isrc))
    return ids


def feedback_entity(item: Mapping[str, object]) -> CatalogEntity | None:
    """Build the exact recording identity marked by the session."""
    artist, title = item.get("artist"), item.get("title")
    if not isinstance(artist, str) or not isinstance(title, str):
        return None
    version = item.get("version_qualifier")
    if isinstance(version, str) and version.casefold() not in title.casefold():
        title = f"{title} ({version})"
    return CatalogEntity(RECORDING, title, tuple(_feedback_ids(item)), artist=artist)


def feedback_node(graph: Graph, entity: CatalogEntity) -> str | None:
    """Match an explicit ID or an unambiguous recording and version."""
    ids = set(entity_ids(entity))
    identity = recording_identity(entity)
    exact = []
    named = []
    for key, node in graph.nodes.items():
        if node.entity.kind is not RECORDING:
            continue
        known = set(entity_ids(node.entity))
        if ids & known:
            exact.append(key)
        elif (not ids or not known) and recording_identity(node.entity) == identity:
            named.append(key)
    matches = exact or named
    return matches[0] if len(matches) == 1 else None


def apply_feedback(graph: Graph, feedback: Sequence[Mapping[str, object]]) -> None:
    """Derive incoming edge modifiers from this run's signed marks."""
    graph.feedback_weights.clear()
    for item in feedback:
        direction, weight = item.get("polarity"), item.get("weight")
        if direction not in ("positive", "negative") or not isinstance(weight, int):
            continue
        if (entity := feedback_entity(item)) and (key := feedback_node(graph, entity)):
            signed = weight if direction == "positive" else -weight
            graph.feedback_weights[key] = max(0.1, 1 + signed / 5)
