from dataclasses import replace
from urllib.parse import urlsplit

from mixhound.services.graph.model import Evidence, Graph, Node
from mixhound.services.identity import normalize
from mixhound.services.ports import (
    CatalogEntity,
    CatalogEntityFacts,
    CatalogEntityType,
    CatalogId,
    CatalogRelation,
)

MIN_ID_PATH_PARTS = 2
MAX_NODES = 1000
FAN_OUT = 16
RECORDING = CatalogEntityType.RECORDING
ARTIST = CatalogEntityType.ARTIST
RELEASE = CatalogEntityType.RELEASE
LABEL = CatalogEntityType.LABEL
WORK = CatalogEntityType.WORK
SUPPORTED = frozenset({RECORDING, ARTIST, RELEASE, LABEL})
INVERSE = {
    "parent_label": "sublabel",
    "covered_by": "cover_of",
    "remixed_by": "remix_of",
    "sampled_by": "samples",
}
NAMESPACES = {
    RECORDING: frozenset({"musicbrainz_recording", "isrc", "bandcamp_track", "beatport_track"}),
    ARTIST: frozenset(
        {"musicbrainz_artist", "discogs_artist", "beatport_artist", "bandcamp_account"}
    ),
    RELEASE: frozenset(
        {
            "musicbrainz_release",
            "musicbrainz_release_group",
            "discogs_release",
            "discogs_master",
            "bandcamp_album",
            "beatport_release",
        }
    ),
    LABEL: frozenset({"musicbrainz_label", "discogs_label", "beatport_label", "bandcamp_account"}),
    WORK: frozenset({"musicbrainz_work"}),
}
GROUP_IDS = frozenset({"musicbrainz_release_group", "discogs_master"})
SIMILAR = frozenset({"similar", "similar_artist_recording"})


def lookup_key(entity: CatalogEntity) -> str:
    """Return the stable key for one request without treating names as identity."""
    ids = entity_ids(entity)
    if ids:
        return f"{entity.kind}:{ids[0].namespace}:{ids[0].value}"
    if entity.url:
        return f"{entity.kind}:url:{entity.url.rstrip('/')}"
    name = f"{entity.name} ({entity.version})" if entity.version else entity.name
    return f"{entity.kind}:name:{normalize(entity.artist or '')}:{normalize(name)}"


def entity_ids(entity: CatalogEntity) -> tuple[CatalogId, ...]:
    """Restrict identity keys to the appropriate entity type and granularity."""
    ids = tuple(item for item in entity.ids if item.namespace in NAMESPACES.get(entity.kind, ()))
    if entity.kind is RELEASE and any(item.namespace not in GROUP_IDS for item in ids):
        ids = tuple(item for item in ids if item.namespace not in GROUP_IDS)
    return tuple(sorted(set(ids), key=lambda item: (item.namespace, item.value)))


def _compatible(ids: set[CatalogId]) -> bool:
    unique = {item for item in ids if item.namespace != "isrc"}
    return len(unique) == len({item.namespace for item in unique})


def _remap(graph: Graph, old: str, new: str) -> None:
    if old == new:
        return
    retired = graph.nodes.pop(old)
    node = graph.nodes[new]
    graph.aliases[old] = new
    node.handle = node.handle or retired.handle
    for handle, key in graph.handles.items():
        if key == old:
            graph.handles[handle] = new
    node.audio = node.audio or retired.audio
    node.listeners = node.listeners if node.listeners is not None else retired.listeners
    node.confirmed |= retired.confirmed
    node.sources = tuple(dict.fromkeys((*node.sources, *retired.sources)))
    for (left, kind, right), evidence in list(graph.edges.items()):
        if old in (left, right):
            del graph.edges[left, kind, right]
            target = (new if left == old else left, kind, new if right == old else right)
            if target[0] != target[2]:
                graph.edges.setdefault(target, set()).update(evidence)
    _remap_indexes(graph, old, new)


def _remap_indexes(graph: Graph, old: str, new: str) -> None:
    if old in graph.feedback_weights:
        graph.feedback_weights[new] = graph.feedback_weights.pop(old)
    graph.neighbors.clear()
    for left, _, right in graph.edges:
        graph.neighbors.setdefault(left, set()).add(right)
    for neighbors in graph.catalog_neighbors.values():
        if old in neighbors:
            neighbors.remove(old)
            neighbors.add(new)
    graph.catalog_neighbors.setdefault(new, set()).update(graph.catalog_neighbors.pop(old, ()))
    for ref, seed in list(graph.seeds.items()):
        if seed.key == old:
            graph.seeds[ref] = replace(seed, key=new)


def _matched_ids(
    graph: Graph,
    entity: CatalogEntity,
    *,
    confirmed: bool,
) -> tuple[set[CatalogId], list[str]] | None:
    ids = set(entity_ids(entity))
    if not _compatible(ids):
        return None
    if not confirmed and len(ids) > 1:
        # A merged catalog relation can bundle IDs based solely on a matching name.
        ids = {item for item in ids if _page_matches(entity.url, item)}
        if len(ids) > 1:
            return None
    keys = [
        key
        for key, node in graph.nodes.items()
        if node.entity.kind == entity.kind and ids.intersection(entity_ids(node.entity))
    ]
    if len(keys) > 1 and not confirmed:
        return None
    for key in keys:
        ids.update(entity_ids(graph.nodes[key].entity))
    if not _compatible(ids):
        return None
    return ids, keys


def admit(
    graph: Graph,
    entity: CatalogEntity,
    context: str,
    *,
    confirmed: bool = False,
    previous: str | None = None,
) -> str | None:
    """Admit a typed identity or a scoped provisional mention."""
    resolved = _matched_ids(graph, entity, confirmed=confirmed)
    if resolved is None:
        return None
    ids, keys = resolved
    key = (
        min(keys)
        if keys
        else (
            lookup_key(replace(entity, ids=tuple(ids)))
            if ids
            else f"{context}|{lookup_key(replace(entity, ids=()))}"
        )
    )
    if (
        key not in graph.nodes
        and len(graph.nodes) >= MAX_NODES
        and not _replaces(
            graph,
            previous,
            entity,
            confirmed=confirmed,
        )
    ):
        return None
    node = graph.nodes.setdefault(key, Node(entity))
    if confirmed or node.entity == entity:
        node.entity = replace(
            entity,
            artist=entity.artist or node.entity.artist,
            url=entity.url or node.entity.url,
            year=entity.year if entity.year is not None else node.entity.year,
            country=entity.country or node.entity.country,
            version=entity.version or node.entity.version,
            ids=tuple(
                sorted(
                    ids | {item for item in entity.ids if item.namespace in GROUP_IDS},
                    key=lambda i: (i.namespace, i.value),
                )
            ),
        )
    for retired in keys:
        _remap(graph, retired, key)
    _promote(graph, previous, key, entity, confirmed=confirmed)
    return key


def _replaces(
    graph: Graph,
    previous: str | None,
    entity: CatalogEntity,
    *,
    confirmed: bool,
) -> bool:
    return bool(
        confirmed
        and previous in graph.nodes
        and not _different_release_level(graph.nodes[previous].entity, entity)
    )


def _promote(
    graph: Graph,
    previous: str | None,
    key: str,
    entity: CatalogEntity,
    *,
    confirmed: bool,
) -> None:
    if previous not in graph.nodes or not confirmed or previous == key:
        return
    if _different_release_level(graph.nodes[previous].entity, entity):
        connects(graph, previous, key, "edition", Evidence("edition", "release", ()))
    else:
        _remap(graph, previous, key)


def _different_release_level(old: CatalogEntity, new: CatalogEntity) -> bool:
    return (
        old.kind is RELEASE
        and bool(entity_ids(old))
        and all(item.namespace in GROUP_IDS for item in entity_ids(old))
        and any(item.namespace not in GROUP_IDS for item in entity_ids(new))
    )


def _page_matches(url: str | None, item: CatalogId) -> bool:
    if not url:
        return False
    parsed = urlsplit(url)
    prefix, _, kind = item.namespace.partition("_")
    path = parsed.path.strip("/").split("/")
    if len(path) < MIN_ID_PATH_PARTS or path[0] != kind.replace("_", "-"):
        return False
    host = (parsed.hostname or "").removeprefix("www.")
    if prefix == "discogs":
        return host == "discogs.com" and path[1].split("-", 1)[0] == item.value
    return prefix == "musicbrainz" and host == "musicbrainz.org" and path[1] == item.value


def connects(graph: Graph, left: str, right: str, kind: str, evidence: Evidence) -> None:
    """Admit an edge and preserve additional evidence for retained neighbors."""
    if left == right:
        return
    neighbors = graph.neighbors.setdefault(left, set())
    if right in neighbors or len(neighbors) < FAN_OUT:
        neighbors.add(right)
        graph.edges.setdefault((left, kind, right), set()).add(evidence)


def _owner(graph: Graph, root: str, fact: Evidence) -> str | None:
    kind = graph.nodes[root].entity.kind
    if fact.scope == kind.value:
        return root
    matches = [
        key
        for key, node in graph.nodes.items()
        if (
            node.entity.kind.value == fact.scope
            or (fact.scope == "release_group" and node.entity.kind is RELEASE)
        )
        and any(
            (origin.url and origin.url == node.entity.url)
            or any(_page_matches(origin.url, item) for item in node.entity.ids)
            for origin in fact.sources
        )
    ]
    return matches[0] if len(matches) == 1 else None


def _artist(graph: Graph, key: str, entity: CatalogEntity, evidence: Evidence) -> None:
    if not entity.artist or normalize(entity.artist) in {"various", "various artists"}:
        return
    ids = tuple(item for item in entity.ids if item.namespace in NAMESPACES[ARTIST])
    target = CatalogEntity(ARTIST, entity.artist, ids)
    previous = next(
        (
            right
            for left, kind, right in graph.edges
            if left == key
            and kind == "performer"
            and normalize(graph.nodes[right].entity.name) == normalize(target.name)
        ),
        None,
    )
    if not ids and previous is not None:
        connects(graph, key, previous, "performer", evidence)
        return
    if previous is not None and graph.nodes[previous].entity.ids:
        previous = None
    if artist := admit(graph, target, key, confirmed=bool(ids), previous=previous):
        connects(graph, key, artist, "performer", evidence)


def _relation_owner(
    graph: Graph,
    root: str,
    entity: CatalogEntity,
    provenance: Evidence,
) -> str | None:
    direct = (
        provenance.kind
        in {
            "appears_on",
            "compilation",
            "remix_of",
            "cover_of",
            "samples",
            "remixed_by",
            "covered_by",
            "sampled_by",
        }
        and entity.kind is RECORDING
    )
    left = root if direct else _owner(graph, root, provenance)
    if left is None and provenance.scope == "artist" and provenance.kind in SIMILAR:
        performers = [
            right for start, kind, right in graph.edges if start == root and kind == "performer"
        ]
        left = performers[0] if len(performers) == 1 else None
    if left is None and provenance.scope == "release" and entity.kind is RECORDING:
        ids = tuple(
            item
            for item in entity.ids
            if any(_page_matches(source.url, item) for source in provenance.sources)
            and item.namespace in NAMESPACES[RELEASE]
        )
        if ids and (
            left := admit(graph, CatalogEntity(RELEASE, entity.name, ids), root, confirmed=True)
        ):
            connects(graph, root, left, "appears_on", provenance)
            graph.catalog_neighbors.setdefault(root, set()).add(
                lookup_key(graph.nodes[left].entity)
            )
    return left


def _relation(graph: Graph, root: str, entity: CatalogEntity, relation: CatalogRelation) -> None:
    target = relation.target
    if not relation.sources or (target.kind not in SUPPORTED and relation.kind != "performance_of"):
        return
    provenance = Evidence(
        relation.kind,
        relation.scope,
        relation.sources,
        relation.note,
        relation.similarity,
    )
    left = _relation_owner(graph, root, entity, provenance)
    if left is None:
        return
    kind = INVERSE.get(relation.kind, relation.kind)
    identity = lookup_key(target)
    if left == root:
        graph.catalog_neighbors.setdefault(root, set()).add(identity)
    if (
        len(graph.neighbors.get(left, ())) >= FAN_OUT
        and not any(
            lookup_key(graph.nodes[key].entity) == identity for key in graph.neighbors[left]
        )
        and relation.kind not in INVERSE
    ):
        return
    exact = kind in {"tracklist", "performance"}
    right = admit(graph, target, f"{left}|{kind}", confirmed=exact)
    if right is None:
        return
    if relation.kind in INVERSE:
        connects(graph, right, left, kind, provenance)
    else:
        connects(graph, left, right, kind, provenance)
    if relation.kind == "release" and graph.nodes[left].entity.kind is ARTIST:
        connects(graph, right, left, "performer", provenance)
    else:
        _artist(graph, right, target, provenance)


def import_facts(graph: Graph, root: str, facts: CatalogEntityFacts) -> None:
    """Attach confirmed scope owners, retaining every provenance on admitted edges."""
    entity = facts.entity
    _artist(graph, root, entity, Evidence("identity", entity.kind.value, facts.sources))
    for relation in sorted(
        facts.relations,
        key=lambda row: (
            row.kind in SIMILAR,
            row.kind not in {"appears_on", "compilation", "co_played", "performance_of"},
            row.kind,
            lookup_key(row.target),
        ),
    ):
        _relation(graph, root, entity, relation)
    _scoped_attributes(graph, root, facts)


def _scoped_attributes(graph: Graph, root: str, facts: CatalogEntityFacts) -> None:
    for credit in sorted(facts.credits, key=lambda item: (item.name, item.role, item.scope)):
        provenance = Evidence("credit", credit.scope, credit.sources, credit.detail)
        if owner := _owner(graph, root, provenance):
            key = f"credit:{owner}:{normalize(credit.name)}:{credit.role}"
            if key in graph.nodes or (
                len(graph.nodes) < MAX_NODES and len(graph.neighbors.get(owner, ())) < FAN_OUT
            ):
                graph.nodes.setdefault(
                    key, Node(CatalogEntity(CatalogEntityType.CREDIT, credit.name))
                )
                connects(graph, owner, key, "credit", provenance)
    for tag in sorted(facts.tags, key=lambda item: (item.kind, item.name)):
        provenance = Evidence("tag", tag.scope, tag.sources)
        if not tag.context_url and (owner := _owner(graph, root, provenance)):
            add_tag(graph, owner, tag.kind, tag.name, provenance)
    for metric in facts.listeners:
        if owner := _owner(graph, root, Evidence("listeners", metric.scope, metric.sources)):
            node = graph.nodes[owner]
            node.listeners = max(node.listeners or 0, metric.count)


def add_tag(graph: Graph, owner: str, kind: str, name: str, evidence: Evidence) -> None:
    """Attach a catalog tag or quoted characteristic to a shared feature."""
    key = f"tag:{kind}:{normalize(name)}"
    if key in graph.nodes or (
        len(graph.nodes) < MAX_NODES and len(graph.neighbors.get(owner, ())) < FAN_OUT
    ):
        graph.nodes.setdefault(key, Node(CatalogEntity(CatalogEntityType.TAG, name)))
        connects(graph, owner, key, "tag", evidence)
