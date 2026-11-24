import heapq
import math
from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass

from mixhound.services.audio_features import similarity
from mixhound.services.graph.build import ARTIST, FAN_OUT, LABEL, RECORDING, RELEASE, SIMILAR
from mixhound.services.graph.model import Evidence, Graph, Node
from mixhound.services.ports import CatalogSource

SCENE_YEARS = 3
MIN_ROSTER_RELEASES = 2
CONVERGENCE = 1e-9
DISCOVERY_CONFIDENCE = {"low": 0.25, "medium": 0.5, "high": 0.75}

type Rows = dict[str, dict[tuple[str, str], float]]
type WeightedNeighbors = dict[tuple[str, str], list[tuple[float, str]]]
type Roster = dict[str, dict[str, set[str]]]


@dataclass(frozen=True)
class RankedLead:
    """A potential recording or artist and its attributed route from a reference."""

    key: str
    reference_id: str
    score: float
    path: tuple[tuple[str, str, str], ...]
    group: str
    source: str
    url: str | None
    sources: tuple[CatalogSource, ...]


def _jaccard(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    shared = sum(min(left.get(key, 0), right.get(key, 0)) for key in left.keys() & right.keys())
    total = sum(max(left.get(key, 0), right.get(key, 0)) for key in left.keys() | right.keys())
    return shared / total if total else 0.0


def _attributes(
    graph: Graph,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, set[str]]]]:
    tags: dict[str, dict[str, float]] = defaultdict(dict)
    labels: dict[str, set[str]] = defaultdict(set)
    performers: dict[str, set[str]] = defaultdict(set)
    for (left, kind, right), evidence in graph.edges.items():
        if kind == "tag":
            tags[left][right] = (
                2.0
                if any(
                    source.name == "discogs" and right.startswith("tag:style:")
                    for fact in evidence
                    for source in fact.sources
                )
                else 1.0
            )
        elif kind == "label" and graph.nodes[left].entity.kind == RELEASE:
            labels[right].add(left)
        elif kind == "label_release":
            labels[left].add(right)
        elif kind == "performer" and graph.nodes[left].entity.kind == RELEASE:
            performers[left].add(right)
        elif kind == "release":
            performers[right].add(left)
    return tags, _roster(graph, labels, performers)


def _roster(
    graph: Graph,
    labels: Mapping[str, set[str]],
    performers: Mapping[str, set[str]],
) -> Roster:
    roster: Roster = defaultdict(lambda: defaultdict(set))
    for label, releases in labels.items():
        for release in releases:
            entity = graph.nodes[release].entity
            group = next(
                (
                    item.value
                    for item in entity.ids
                    if item.namespace
                    in {
                        "discogs_master",
                        "musicbrainz_release_group",
                    }
                ),
                release,
            )
            for artist in performers.get(release, ()):
                if graph.nodes[artist].entity.ids:
                    roster[label][artist].add(group)
    return roster


def _score_maxima(graph: Graph) -> dict[tuple[str, str], float]:
    maxima: dict[tuple[str, str], float] = defaultdict(float)
    for (left, _, _), facts in graph.edges.items():
        for fact in facts:
            for observation in fact.similarity:
                if observation.score is not None:
                    key = left, observation.source.name
                    maxima[key] = max(maxima[key], observation.score)
    return maxima


def _catalog_transitions(graph: Graph) -> Rows:
    rows: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)
    maxima = _score_maxima(graph)
    for (left, kind, right), facts in sorted(graph.edges.items()):
        observations = [observation for fact in facts for observation in fact.similarity]
        weight = 1.0
        if kind == "discovered":
            weight = max(
                (DISCOVERY_CONFIDENCE.get(fact.confidence or "low", 0.25) for fact in facts),
                default=0.0,
            )
        elif observations:
            weight = max(
                1 / observation.rank
                if observation.score is None
                else max(0.0, observation.score) / (maxima[left, observation.source.name] or 1)
                for observation in observations
            )
        if weight:
            rows[left][kind, right] = weight
            if kind not in SIMILAR and kind != "discovered":
                rows[right][kind, left] = weight
    return rows


def _derived_transitions(graph: Graph, rows: Rows) -> None:
    tags, roster = _attributes(graph)
    best: WeightedNeighbors = defaultdict(list)
    keys = sorted(
        set(tags)
        | set(roster)
        | {key for key, node in graph.nodes.items() if node.audio is not None}
    )
    for index, left in enumerate(keys):
        for right in keys[index + 1 :]:
            a, b = graph.nodes[left], graph.nodes[right]
            _feature_transitions(best, left, right, graph, tags)
            if a.entity.kind == LABEL and b.entity.kind == LABEL:
                _roster_transitions(best, left, right, roster)

    for (origin, kind), neighbors in best.items():
        for weight, destination in sorted(neighbors):
            rows[origin][kind, destination] = weight


def _offer(
    best: WeightedNeighbors,
    origin: str,
    destination: str,
    kind: str,
    weight: float,
) -> None:
    neighbors = best[origin, kind]
    candidate = (weight, destination)
    if len(neighbors) < FAN_OUT:
        heapq.heappush(neighbors, candidate)
    elif candidate > neighbors[0]:
        heapq.heapreplace(neighbors, candidate)


def _both(
    best: WeightedNeighbors,
    left: str,
    right: str,
    kind: str,
    weight: float,
) -> None:
    _offer(best, left, right, kind, weight)
    _offer(best, right, left, kind, weight)


def _feature_transitions(
    best: WeightedNeighbors,
    left: str,
    right: str,
    graph: Graph,
    tags: dict[str, dict[str, float]],
) -> None:
    a, b = graph.nodes[left], graph.nodes[right]
    one, two = tags.get(left, {}), tags.get(right, {})
    if shared := one.keys() & two.keys():
        weight = _jaccard(one, two)
        _both(best, left, right, "traits", weight)
        if _same_scene(a, b, shared):
            _both(best, left, right, "scene", weight)
    if a.audio is not None and b.audio is not None:
        _both(best, left, right, "audio", similarity(a.audio, b.audio) / 100)


def _same_scene(a: Node, b: Node, shared: set[str]) -> bool:
    one, two = a.entity, b.entity
    return bool(
        one.country
        and one.country == two.country
        and one.year is not None
        and two.year is not None
        and abs(one.year - two.year) <= SCENE_YEARS
        and any(tag.startswith("tag:style:") for tag in shared)
    )


def _roster_transitions(best: WeightedNeighbors, left: str, right: str, roster: Roster) -> None:
    one, two = roster.get(left, {}), roster.get(right, {})
    common = one.keys() & two.keys()
    weight = _jaccard(
        {artist: float(len(ids)) for artist, ids in one.items()},
        {artist: float(len(ids)) for artist, ids in two.items()},
    )
    for origin, dest, by_artist in ((left, right, two), (right, left, one)):
        if len({release for key in common for release in by_artist[key]}) >= MIN_ROSTER_RELEASES:
            _offer(best, origin, dest, "roster", weight)


def _transitions(graph: Graph) -> Rows:
    rows = _catalog_transitions(graph)
    _derived_transitions(graph, rows)
    for row in rows.values():
        for edge, weight in row.items():
            _, target = edge
            node = graph.nodes[target]
            popularity = node.listeners if node.listeners is not None else len(rows.get(target, ()))
            feedback = graph.feedback_weights.get(target, 1.0)
            row[edge] = weight * feedback / (1 + math.log1p(max(0, popularity)))
    return rows


def _pagerank(
    rows: dict[str, dict[tuple[str, str], float]],
    seeds: dict[str, float],
) -> dict[str, float]:
    total = sum(seeds.values())
    if not total:
        return {}
    teleport = {key: value / total for key, value in seeds.items()}
    scores = teleport
    for _ in range(60):
        next_scores: dict[str, float] = defaultdict(float)
        dangling = 0.0
        for key, value in scores.items():
            row = rows.get(key, {})
            denom = sum(row.values())
            if denom:
                for (_, target), weight in row.items():
                    next_scores[target] += 0.85 * value * weight / denom
            else:
                dangling += value
        for key, share in teleport.items():
            next_scores[key] += (0.15 + 0.85 * dangling) * share
        if (
            sum(
                abs(next_scores.get(k, 0) - scores.get(k, 0))
                for k in scores.keys() | next_scores.keys()
            )
            < CONVERGENCE
        ):
            return next_scores
        scores = next_scores
    return scores


def _trace(
    graph: Graph,
    rows: Rows,
    queue: deque[str],
    routes: dict[str, tuple[str, tuple[tuple[str, str, str], ...]]],
) -> None:
    while queue:
        left = queue.popleft()
        ref, path = routes[left]
        for kind, right in sorted(
            rows.get(left, {}),
            key=lambda edge: (
                not bool(
                    graph.edges.get((left, *edge)) or graph.edges.get((edge[1], edge[0], left))
                ),
                -rows[left][edge],
                edge,
            ),
        ):
            if right not in routes:
                routes[right] = ref, (*path, (left, kind, right))
                queue.append(right)


def _edge_facts(graph: Graph, left: str, kind: str, right: str) -> set[Evidence]:
    facts = graph.edges.get((left, kind, right)) or graph.edges.get((right, kind, left))
    if facts:
        return facts
    if kind in {"traits", "scene"}:
        shared = {
            target
            for origin, relation, target in graph.edges
            if origin == left and relation == "tag" and (right, "tag", target) in graph.edges
        }
        return {
            fact
            for key in shared
            for owner in (left, right)
            for fact in graph.edges[owner, "tag", key]
        }
    if kind == "roster":
        return {
            fact
            for (origin, relation, target), evidence in graph.edges.items()
            if (relation == "label_release" and origin in {left, right})
            or (relation == "label" and target in {left, right})
            for fact in evidence
        }
    return set()


def rank(graph: Graph) -> list[RankedLead]:
    """Rank recordings and artist directions and retain their shortest sourced routes."""
    rows = _transitions(graph)
    positive: dict[str, float] = defaultdict(float)
    negative: dict[str, float] = defaultdict(float)
    routes: dict[str, tuple[str, tuple[tuple[str, str, str], ...]]] = {}
    queue: deque[str] = deque()
    for seed in sorted(graph.seeds.values(), key=lambda item: (-item.priority, item.reference_id)):
        if seed.negative:
            negative[seed.key] += seed.priority
        else:
            positive[seed.key] += seed.priority
            if seed.key not in routes:
                routes[seed.key] = seed.reference_id, ()
                queue.append(seed.key)
    scores, penalty = _pagerank(rows, positive), _pagerank(rows, negative)
    _trace(graph, rows, queue, routes)
    output = []
    for key, (ref, path) in routes.items():
        entity = graph.nodes[key].entity
        score = scores.get(key, 0) - 0.5 * penalty.get(key, 0)
        if (
            not path
            or score <= 0
            or key in negative
            or not (entity.kind == ARTIST or (entity.kind == RECORDING and entity.artist))
        ):
            continue
        kinds = {kind for _, kind, _ in path}
        group = (
            "label_scene"
            if kinds
            & {"label", "label_release", "sublabel", "roster", "scene", "compilation", "co_played"}
            else "collaborators"
            if kinds & {"credit", "member", "project", "associated", "alias"}
            else "traits"
        )
        facts = {
            source
            for left, kind, right in path
            for fact in _edge_facts(graph, left, kind, right)
            for source in fact.sources
        }
        origins = sorted(facts, key=lambda origin: (origin.name, origin.url or ""))
        source = (
            "lastfm"
            if origins and all(origin.name == "lastfm" for origin in origins)
            else next((origin.name for origin in origins if origin.name != "lastfm"), "graph")
        )
        output.append(
            RankedLead(
                key,
                ref,
                score,
                path,
                group,
                source,
                entity.url or next((origin.url for origin in origins if origin.url), None),
                tuple(origins),
            )
        )
    return sorted(output, key=lambda item: (-item.score, item.key))
