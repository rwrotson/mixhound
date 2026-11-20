from dataclasses import replace

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from mixhound.agents.history import KEEP_RECENT, MARKER, compact_tool_results
from mixhound.agents.runner import PydanticResearchAgents
from mixhound.models.domain import SonicProfile
from mixhound.models.research import ResearchSummary
from mixhound.services.ports import SearchHit
from mixhound.tools.deps import Toolbox
from tests.fakes import FakeCatalog, FakeFetch, Reply
from tests.support.agents import FakeSearch, call, tool_deps
from tests.unit.agents.test_runner import FakeModels

OUTPUT = ResearchSummary(sonic_profile=SonicProfile(summary="Hushed"), summary="Done.")
PAGE = "x" * 1000


def _fetch(number: int, notes: int = 0) -> list[ModelMessage]:
    """One fetch_page round trip, followed by `notes` record_candidate calls."""
    call_id = f"fetch-{number}"
    messages: list[ModelMessage] = [
        ModelResponse(parts=[ToolCallPart("fetch_page", {"url": f"https://p/{number}"}, call_id)]),
        ModelRequest(parts=[ToolReturnPart("fetch_page", PAGE, call_id)]),
    ]
    for note in range(notes):
        note_id = f"note-{number}-{note}"
        messages += [
            ModelResponse(parts=[ToolCallPart("record_candidate", {}, note_id)]),
            ModelRequest(parts=[ToolReturnPart("record_candidate", "Noted.", note_id)]),
        ]
    return messages


def _history(fetches: int) -> list[ModelMessage]:
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart("Find recordings.")])]
    for number in range(fetches):
        messages += _fetch(number)
    return messages


def _contents(messages: list[ModelMessage], tool: str = "fetch_page") -> list[str]:
    return [
        str(part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == tool
    ]


def test_history_shorter_than_two_blocks_is_kept_whole() -> None:
    messages = _history(2 * KEEP_RECENT - 1)

    assert compact_tool_results(messages) == messages


def test_oldest_block_is_compacted_and_recent_results_stay_whole() -> None:
    messages = _history(2 * KEEP_RECENT)

    compacted = compact_tool_results(messages)

    contents = _contents(compacted)
    assert all(content.startswith(MARKER) for content in contents[:KEEP_RECENT])
    assert contents[KEEP_RECENT:] == [PAGE] * KEEP_RECENT
    assert contents[0] == (
        f"{MARKER}fetch_page https://p/0: 1000 chars read, 0 candidates noted after it; "
        "fetch it again to reread (served from cache)."
    )
    ids = [
        part.tool_call_id
        for message in compacted
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert ids == [f"fetch-{number}" for number in range(2 * KEEP_RECENT)]
    assert _contents(messages) == [PAGE] * 2 * KEEP_RECENT


def test_compacted_prefix_stays_stable_until_the_next_block() -> None:
    first = compact_tool_results(_history(2 * KEEP_RECENT))
    grown = first + [
        message for n in range(2 * KEEP_RECENT, 3 * KEEP_RECENT - 1) for message in _fetch(n)
    ]

    again = compact_tool_results(grown)

    assert again[: len(first)] == first
    assert compact_tool_results(again) == again
    assert sum(content.startswith(MARKER) for content in _contents(again)) == KEEP_RECENT


def test_stubs_describe_search_catalog_and_noted_candidates() -> None:
    listing = (
        "1. Words\n   https://low.example/words\n   Slowcore\n2. Bare\n   https://bare.example"
    )
    messages: list[ModelMessage] = [
        ModelResponse(parts=[ToolCallPart("search_web", {"query": "low words"}, "s")]),
        ModelRequest(parts=[ToolReturnPart("search_web", listing, "s")]),
        ModelResponse(
            parts=[ToolCallPart("describe_recording", {"artist": "Low", "title": "Words"}, "d")]
        ),
        ModelRequest(parts=[ToolReturnPart("describe_recording", "dossier", "d")]),
        *_fetch(0, notes=2),
        *_fetch(1),
    ]

    compacted = compact_tool_results(messages, keep_recent=1)

    assert _contents(compacted, "search_web") == [
        f'{MARKER}search_web "low words": 2 results: https://low.example/words https://bare.example'
    ]
    assert _contents(compacted, "describe_recording") == [
        f"{MARKER}describe_recording Low — Words: catalog dossier read (7 chars); "
        "call again if needed."
    ]
    assert "2 candidates noted after it" in _contents(compacted)[0]
    assert _contents(compacted)[1] == PAGE
    assert _contents(compacted, "record_candidate") == ["Noted.", "Noted."]


async def test_research_agent_sees_old_pages_compacted() -> None:
    seen: list[list[str]] = []
    fetches = 2 * KEEP_RECENT

    async def play(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_contents(messages))
        step = len(seen)
        if step <= fetches:
            return ModelResponse(
                parts=[ToolCallPart("fetch_page", {"url": f"https://p.example/{step}"})]
            )
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, OUTPUT.model_dump(mode="json"))]
        )

    pages: dict[str, Reply] = {
        f"p.example/{number}": b"<p>page</p>" for number in range(1, fetches + 1)
    }
    toolbox = Toolbox(FakeFetch(pages), FakeCatalog(), FakeSearch([SearchHit("T", "https://a")]))
    runner = PydanticResearchAgents(FakeModels(FunctionModel(play)), toolbox)

    await runner.research(
        tool_deps().state, replace(call(), requests=fetches + 1), "Find recordings."
    )

    last = seen[-1]
    assert len(last) == fetches
    assert all(content.startswith(MARKER) for content in last[:KEEP_RECENT])
    assert not any(content.startswith(MARKER) for content in last[KEEP_RECENT:])
