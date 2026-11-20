import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ToolCallPart,
    ToolReturnPart,
)

from mixhound.tools.deps import ToolDeps

# Results kept whole; older ones are compacted in blocks of this size so the prefix stays stable
# between blocks and prompt caching keeps working.
KEEP_RECENT = 4
COMPACTED = frozenset({"fetch_page", "search_web", "describe_recording"})
MARKER = "[compacted] "
_RESULT_URL = re.compile(r"^\s+(https?://\S+)$", re.MULTILINE)


def _stub(part: ToolReturnPart, args: dict[str, object], notes: int) -> str:
    content = part.content if isinstance(part.content, str) else str(part.content)
    if part.tool_name == "fetch_page":
        return (
            f"{MARKER}fetch_page {args.get('url', '?')}: {len(content)} chars read, "
            f"{notes} candidates noted after it; fetch it again to reread (served from cache)."
        )
    if part.tool_name == "search_web":
        urls = _RESULT_URL.findall(content)
        return (
            f'{MARKER}search_web "{args.get("query", "")}": {len(urls)} results: {" ".join(urls)}'
        )
    return (
        f"{MARKER}describe_recording {args.get('artist', '?')} — {args.get('title', '?')}: "
        f"catalog dossier read ({len(content)} chars); call again if needed."
    )


@dataclass
class _Result:
    """A compactable tool result, where it sits and the candidates noted after it."""

    index: int
    request: ModelRequest
    position: int
    part: ToolReturnPart
    notes: int = 0


def _scan(messages: Sequence[ModelMessage]) -> tuple[dict[str, dict[str, object]], list[_Result]]:
    """Tool-call arguments by call id and the compactable results in order."""
    calls: dict[str, dict[str, object]] = {}
    results: list[_Result] = []
    for index, message in enumerate(messages):
        if isinstance(message, ModelRequest):
            results += [
                _Result(index, message, position, part)
                for position, part in enumerate(message.parts)
                if isinstance(part, ToolReturnPart) and part.tool_name in COMPACTED
            ]
            continue
        for part in message.parts:
            if isinstance(part, ToolCallPart):
                calls[part.tool_call_id] = part.args_as_dict()
                if part.tool_name == "record_candidate" and results:
                    results[-1].notes += 1
    return calls, results


def compact_tool_results(
    messages: Sequence[ModelMessage], keep_recent: int = KEEP_RECENT
) -> list[ModelMessage]:
    """Replace old page, search and catalog results with one-line stubs; recent ones stay whole."""
    calls, results = _scan(messages)
    count = max(len(results) - keep_recent, 0) // keep_recent * keep_recent
    replaced: dict[int, list[ModelRequestPart]] = {}
    for result in results[:count]:
        part = result.part
        if isinstance(part.content, str) and part.content.startswith(MARKER):
            continue
        parts = replaced.setdefault(result.index, list(result.request.parts))
        stub = _stub(part, calls.get(part.tool_call_id, {}), result.notes)
        parts[result.position] = replace(part, content=stub)
    return [
        replace(message, parts=replaced[index])
        if index in replaced and isinstance(message, ModelRequest)
        else message
        for index, message in enumerate(messages)
    ]


async def _compact(messages: list[ModelMessage]) -> list[ModelMessage]:
    return compact_tool_results(messages)


def history() -> ProcessHistory[ToolDeps]:
    """A capability that compacts old tool results before every model request."""
    return ProcessHistory(_compact)
