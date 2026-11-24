from uuid import UUID

from mixhound.models.domain import DiscoveryTrack
from mixhound.services.deep_pool import DEEP_ROUTES
from mixhound.services.listening import wanted
from mixhound.services.pages import page_text_matches
from mixhound.services.run_state import RESEARCH_STAGE, RunState
from mixhound.services.strategies import STRATEGIES

WEB_TOOLS = ("search_web", "fetch_page")
CATALOG_TOOLS = ("lookup_reference", "describe_recording", "graph_neighbors", "expand")


def web_finds(state: RunState, tracks: list[DiscoveryTrack]) -> set[UUID]:
    """Identify recordings named on the web pages cited as their discovery paths."""
    pages = dict(state.pages.values())
    pages.update({url: page for url, (_, page) in state.pages.items()})
    return {
        track.id
        for track in tracks
        if any(
            path.strategy == "web"
            and path.source_url is not None
            and (page := pages.get(path.source_url)) is not None
            and page_text_matches(page.text(), wanted(track), exact_version=True)
            for path in track.discovery_paths
        )
    }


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
        if (
            label == RESEARCH_STAGE
            or label in STRATEGIES
            or label.removesuffix("_extension") in DEEP_ROUTES
        ):
            web += sum(usage.tool_calls.get(tool, 0) for tool in WEB_TOOLS)
            catalog += sum(usage.tool_calls.get(tool, 0) for tool in CATALOG_TOOLS)
    return {
        "web_actions": _share(web, web + catalog),
        "web_discoveries": _share(state.web_discoveries, len(state.run.results)),
    }
