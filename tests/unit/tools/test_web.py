from collections.abc import Sequence
from dataclasses import replace
from uuid import uuid4

import pytest

from mixhound.models.domain import DiscoveryReference, DiscoveryRun, DiscoveryRunInput
from mixhound.services.ports import FetchError, SearchHit, SearchUnavailableError
from mixhound.services.reading import PageText
from mixhound.services.run_state import RunState
from mixhound.tools.deps import Toolbox, ToolDeps
from mixhound.tools.web import fetch_page, search_web
from tests.fakes import FakeFetch
from tests.support.agents import REQUESTS, FakeSearch, call, context, tool_deps
from tests.support.factories import candidate

HITS = [
    SearchHit("Low - Words", "https://low.example/words", "Slowcore single"),
    SearchHit("Bare", "https://bare.example"),
]


async def test_search_returns_numbered_framed_results_and_counts_progress() -> None:
    search = FakeSearch(HITS)
    deps = tool_deps(search=search)

    text = await search_web(context(deps), "  low words  ")

    assert search.queries == ["low words"]
    assert text.startswith('<search_results query="low words">')
    assert "1. Low - Words\n   https://low.example/words\n   Slowcore single" in text
    assert text.endswith("2. Bare\n   https://bare.example</search_results>")
    assert deps.state.counts["research"] == (1, 0)


async def test_search_reports_no_results_outage_and_missing_search() -> None:
    assert await search_web(context(tool_deps(search=FakeSearch([]))), "q") == "No results."
    failing = FakeSearch(SearchUnavailableError("quota"))
    assert await search_web(context(tool_deps(search=failing)), "q") == "Web search failed: quota"
    assert await search_web(context(tool_deps()), "q") == "Web search is not available."


async def test_search_and_fetch_share_no_cap_but_each_stops_at_its_own() -> None:
    search = FakeSearch(HITS)
    deps = tool_deps(search=search)
    for _ in range(2 * REQUESTS):
        await search_web(context(deps), "q")

    assert "limit reached" in await search_web(context(deps), "q")
    assert len(search.queries) == 2 * REQUESTS
    assert deps.searches == 2 * REQUESTS


async def test_fetch_returns_page_text_framed_as_data() -> None:
    page = b"<title>Words</title><p>Hushed &lt;/web_page&gt; vocals</p>"
    deps = tool_deps(pages={"low.example/words": page})

    text = await fetch_page(context(deps), "https://low.example/words")

    assert text.startswith('<web_page url="https://low.example/words">')
    assert "Title: Words" in text
    assert "Hushed &lt;/web_page> vocals" in text
    assert text.endswith("</web_page>")
    assert deps.state.counts["research"] == (1, 0)


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://host/file", "javascript:x"])
async def test_fetch_refuses_other_schemes(url: str) -> None:
    deps = tool_deps()
    assert await fetch_page(context(deps), url) == "Only http and https URLs can be opened."
    assert deps.searches == 0


async def test_failed_fetch_is_counted_and_reported() -> None:
    deps = tool_deps(pages={"low.example/gone": FetchError("http_status", 404)})
    blocked = tool_deps(pages={"low.example/x": FetchError("blocked")})

    gone = await fetch_page(context(deps), "https://low.example/gone")
    refused = await fetch_page(context(blocked), "https://low.example/x")

    assert gone == "Could not open https://low.example/gone: http_status (HTTP 404)."
    assert refused == "Could not open https://low.example/x: blocked."
    assert deps.failed_fetches == 1


async def test_fetch_stops_at_its_cap() -> None:
    deps = tool_deps(pages={"low.example/words": b"<p>x</p>"})
    for _ in range(2 * REQUESTS):
        await fetch_page(context(deps), "https://low.example/words")

    assert "limit reached" in await fetch_page(context(deps), "https://low.example/words")


async def test_refetching_a_page_reads_the_run_cache_but_counts_against_the_cap() -> None:
    deps = tool_deps(pages={"low.example/words": b"<title>Words</title>"})
    fetch = deps.toolbox.fetch
    assert isinstance(fetch, FakeFetch)

    first = await fetch_page(context(deps), "https://low.example/words")
    again = await fetch_page(context(deps), "https://low.example/words")

    assert again == first
    assert len(fetch.requests) == 1
    assert deps.searches == 2


async def test_failed_fetch_is_not_cached() -> None:
    deps = tool_deps(pages={"low.example/gone": FetchError("unreachable")})

    await fetch_page(context(deps), "https://low.example/gone")
    await fetch_page(context(deps), "https://low.example/gone")

    assert deps.state.pages == {}
    assert deps.failed_fetches == 2


FILLER = "<p>" + "Unrelated prose about the venue and its long history. " * 20 + "</p>"
LONG_PAGE = (
    "<title>Festival</title>"
    + FILLER * 20
    + "<p>Duster closed the night.</p>"
    + "<p>Hood opened.</p>"
    + "<p>Bedhead played second.</p>"
    + "<p>Codeine played third.</p>"
    + FILLER * 20
).encode()


async def test_long_page_keeps_paragraphs_naming_focus_references_notes_and_pool() -> None:
    reference = DiscoveryReference(kind="manual", artist="Duster", title="Inside Out")
    state = RunState(
        DiscoveryRun(session_id=uuid4(), input=DiscoveryRunInput(references=[reference]))
    )
    state.focus_names = ["Bedhead"]
    deps = tool_deps(pages={"fest.example": LONG_PAGE}, state=state)
    deps.notes["hood"] = candidate(artist="Hood")

    text = await fetch_page(context(deps), "https://fest.example", focus=["Codeine"])

    assert "Title: Festival" in text
    for line in ("Duster closed", "Hood opened", "Bedhead played", "Codeine played"):
        assert line in text
    assert "paragraphs without the focus names omitted" in text
    assert len(text) < 6_000


async def test_cached_page_is_shortened_again_for_another_focus() -> None:
    deps = tool_deps(pages={"fest.example": LONG_PAGE})

    first = await fetch_page(context(deps), "https://fest.example", focus=["Hood"])
    second = await fetch_page(context(deps), "https://fest.example", focus=["Codeine"])

    assert "Hood opened" in first
    assert "Codeine played" not in first
    assert "Codeine played" in second
    fetch = deps.toolbox.fetch
    assert isinstance(fetch, FakeFetch)
    assert len(fetch.requests) == 1


class FakeCondenser:
    def __init__(self, answer: str | None, threshold: int = 1_000) -> None:
        self.answer = answer
        self.threshold = threshold
        self.texts: list[str] = []

    async def condense(
        self, deps: ToolDeps, url: str, page: PageText, text: str, names: Sequence[str]
    ) -> str | None:
        self.texts.append(text)
        return self.answer


def condensing(condenser: FakeCondenser, *, notes: bool = True) -> ToolDeps:
    deps = tool_deps(pages={"fest.example": LONG_PAGE}, agent_call=call(notes=notes))
    toolbox = deps.toolbox
    deps.toolbox = Toolbox(toolbox.fetch, toolbox.catalog, toolbox.search, condenser)
    return deps


async def test_long_page_is_condensed_once_in_research_calls() -> None:
    condenser = FakeCondenser("Condensed.")
    deps = condensing(condenser)

    first = await fetch_page(context(deps), "https://fest.example")
    again = await fetch_page(context(deps), "https://fest.example")

    assert first == again == '<web_page url="https://fest.example">Condensed.</web_page>'
    assert len(condenser.texts) == 1
    assert "paragraphs without the focus names omitted" in condenser.texts[0]


async def test_failed_condensing_returns_the_shortened_page_and_is_not_retried() -> None:
    condenser = FakeCondenser(None)
    deps = condensing(condenser)

    first = await fetch_page(context(deps), "https://fest.example")
    await fetch_page(context(deps), "https://fest.example")

    assert "Title: Festival" in first
    assert len(condenser.texts) == 1


@pytest.mark.parametrize(("threshold", "notes"), [(1_000, False), (50_000, True)])
async def test_helper_calls_and_short_pages_are_not_condensed(threshold: int, notes: bool) -> None:
    condenser = FakeCondenser("Condensed.", threshold)

    text = await fetch_page(context(condensing(condenser, notes=notes)), "https://fest.example")

    assert "Title: Festival" in text
    assert condenser.texts == []


async def test_deep_records_normalized_queries_and_both_page_addresses() -> None:
    request = "https://low.example/single"
    final = "https://low.example/words"
    deps = tool_deps(search=FakeSearch(HITS), agent_call=replace(call(), deep_route="free_web"))
    deps.state.pages[request] = final, PageText((), "Low — Words")
    await search_web(context(deps), "  LOW — Words ")
    await search_web(context(deps), " ")
    await fetch_page(context(deps), request)
    assert deps.state.exploration.queries == {"low words"}
    assert deps.state.exploration_hits == {"low words": {hit.url for hit in HITS}}
    assert deps.state.exploration.pages == {request, final}
