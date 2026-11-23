from contextlib import suppress
from dataclasses import replace

from pydantic import TypeAdapter, ValidationError

from mixhound.models.domain import DiscoveryReference, DiscoveryRun, DiscoveryTrack
from mixhound.services.audio_features import AudioFeatures
from mixhound.services.graph.build import RECORDING, entity_ids, lookup_key
from mixhound.services.graph.expand import reference_entity
from mixhound.services.graph.model import Evidence, Graph, Node
from mixhound.services.graph.snapshot import GraphSnapshot
from mixhound.services.ports import CatalogEntity, CatalogId, CatalogSource

AUDIO = TypeAdapter(AudioFeatures)


def _recording(track: DiscoveryTrack, url: str | None) -> CatalogEntity:
    title = track.title
    if track.version_qualifier and track.version_qualifier.casefold() not in title.casefold():
        title = f"{title} ({track.version_qualifier})"
    mbid = (track.external_recording_id or "").removeprefix("mbid:")
    ids = []
    if (track.external_recording_id or "").startswith("mbid:") and mbid:
        ids.append(CatalogId("musicbrainz_recording", mbid))
    if track.isrc:
        ids.append(CatalogId("isrc", track.isrc))
    return CatalogEntity(RECORDING, title, tuple(ids), url, track.artist, year=track.year)


def _recording_node(graph: Graph, track: DiscoveryTrack, observed: Graph | None) -> str:
    sources = tuple(
        CatalogSource(source.source_type, source.url)
        for source in track.sources
        if source.reachable is True and source.matches_recording is True
    )
    url = next(
        (
            source.url
            for source in track.sources
            if source.target_type == "track"
            and source.reachable is True
            and source.matches_recording is True
        ),
        None,
    )
    entity = _recording(track, url)
    key = (
        lookup_key(entity)
        if entity.ids or entity.url
        else f"published:{track.id}|{lookup_key(entity)}"
    )
    if observed is not None:
        ids = set(entity_ids(entity))
        matches = [
            (known_key, node.entity)
            for known_key, node in observed.nodes.items()
            if node.entity.kind is RECORDING and ids.intersection(entity_ids(node.entity))
        ]
        if len(matches) == 1:
            key, known = matches[0]
            entity = replace(
                known,
                ids=tuple(dict.fromkeys((*known.ids, *entity.ids))),
                url=known.url or entity.url,
                year=known.year if known.year is not None else entity.year,
            )
    node = graph.nodes.setdefault(key, Node(entity, confirmed=True, sources=sources))
    node.sources = tuple(dict.fromkeys((*node.sources, *sources)))
    if track.audio_features:
        # Some older results only kept a subset of the measurements.
        with suppress(ValidationError):
            node.audio = AUDIO.validate_python(track.audio_features)
    return key


def _reference_node(graph: Graph, reference: DiscoveryReference, observed: Graph | None) -> str:
    seed = observed.seeds.get(str(reference.id)) if observed is not None else None
    if seed is not None and observed is not None:
        graph.nodes.setdefault(seed.key, observed.nodes[seed.key])
        return seed.key
    entity = reference_entity(reference)
    key = f"{reference.id}|{lookup_key(entity)}"
    graph.nodes.setdefault(key, Node(entity))
    return key


def import_publication(
    snapshot: GraphSnapshot, run: DiscoveryRun, observed: Graph | None = None
) -> None:
    """Recover published facts and paths with exactly one attributable reference."""
    if run.status != "completed" or run.id in snapshot.published_runs:
        return
    graph = Graph()
    references = {ref.id: ref for ref in run.input.references if ref.polarity == "positive"}
    for track in run.results:
        if track.verification != "verified":
            continue
        right = _recording_node(graph, track, observed)
        closest = references.keys() & set(track.closest_reference_ids)
        if len(closest) != 1:
            continue
        left = _reference_node(graph, references[next(iter(closest))], observed)
        if left == right:
            continue
        for path in track.discovery_paths:
            if path.strategy.strip() and path.explanation.strip():
                graph.edges.setdefault((left, "discovered", right), set()).add(
                    Evidence(
                        "published",
                        "recording",
                        (CatalogSource("investigation", path.source_url),),
                        path.explanation,
                        run_id=run.id,
                        strategy=path.strategy,
                        confidence=track.confidence,
                    )
                )
    snapshot.merge(graph)
    snapshot.published_runs.add(run.id)
