from mixhound.models.domain import DiscoveryTrack
from mixhound.services.graph.build import RECORDING, entity_ids
from mixhound.services.graph.model import Graph
from mixhound.services.identity import fold, identity_matches, name_variants
from mixhound.services.listening import wanted
from mixhound.services.pages import page_text_matches
from mixhound.services.ports import CatalogId
from mixhound.services.run_state import RESEARCH_STAGE, RunState
from mixhound.services.strategies import STRATEGIES

WEB_TOOLS = ("search_web", "fetch_page")
CATALOG_TOOLS = ("lookup_reference", "describe_recording", "graph_neighbors", "expand")


def _in_graph(state: RunState, graph: Graph, track: DiscoveryTrack) -> bool:
    recording = state.recordings.get(track.id)
    ids = (
        set(entity_ids(recording.entity_facts.entity))
        if recording and recording.entity_facts
        else set()
    )
    if track.external_recording_id and track.external_recording_id.startswith("mbid:"):
        ids.add(
            CatalogId("musicbrainz_recording", track.external_recording_id.removeprefix("mbid:"))
        )
    if track.isrc:
        ids.add(CatalogId("isrc", track.isrc))
    namespaces = {item.namespace for item in ids}
    identity = wanted(track)
    artists = {
        fold(name)
        for artist in (identity.artist, identity.alternates[0])
        if artist
        for name in name_variants(artist)
    }
    for node in graph.nodes.values():
        entity = node.entity
        if entity.kind is not RECORDING:
            continue
        known = set(entity_ids(entity))
        if known & ids or (
            entity.artist
            and not any(item.namespace in namespaces for item in known)
            and any(fold(name) in artists for name in name_variants(entity.artist))
            and identity_matches(entity.artist, entity.name, identity)
        ):
            return True
    return False


def web_discoveries(state: RunState, graph: Graph, tracks: list[DiscoveryTrack]) -> int:
    """Count verified results independently found on a page read during research."""
    pages = dict(state.pages.values())
    pages.update({url: page for url, (_, page) in state.pages.items()})
    return sum(
        any(
            path.strategy == "web"
            and path.source_url is not None
            and (page := pages.get(path.source_url)) is not None
            and page_text_matches(page.text(), wanted(track), exact_version=True)
            for path in track.discovery_paths
        )
        and not _in_graph(state, graph, track)
        for track in tracks
    )


def _share(numerator: int, denominator: int) -> dict[str, int | float | None]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "share": numerator / denominator if denominator else None,
    }


def web_metrics(state: RunState) -> dict[str, dict[str, int | float | None]]:
    """Summarize web finds and research actions using the existing tool telemetry."""
    web = catalog = 0
    for label, usage in state.usage.items():
        if label == RESEARCH_STAGE or label in STRATEGIES:
            web += sum(usage.tool_calls.get(tool, 0) for tool in WEB_TOOLS)
            catalog += sum(usage.tool_calls.get(tool, 0) for tool in CATALOG_TOOLS)
    return {
        "web_actions": _share(web, web + catalog),
        "web_discoveries": _share(state.web_discoveries, len(state.run.results)),
    }
