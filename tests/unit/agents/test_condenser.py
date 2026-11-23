import asyncio
import json
from uuid import UUID, uuid4

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from structlog.testing import capture_logs

from mixhound.agents import condenser as condenser_module
from mixhound.agents.condenser import PageCondenser
from mixhound.infrastructure.cache import MemoryCache
from mixhound.services.cache import run_reuse
from mixhound.services.reading import PageText
from tests.support.agents import tool_deps
from tests.unit.agents.test_runner import FakeModels

TEXT = "Hood played Diesel Bus.\n\nCodeine closed the night."
PAGE = PageText(("Title: Festival",), TEXT)
VERIFIED = {"artist": "Hood", "title": "Diesel Bus", "relation": "played", "quote": "Hood played"}
INVENTED = {"artist": "Bedhead", "relation": "opened", "quote": "Bedhead opened the night"}
URL = "https://fest.example"


def answer(digest: dict[str, object]) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, digest)])

    return FunctionModel(respond)


def condenser(model: FunctionModel) -> tuple[PageCondenser, FakeModels]:
    models = FakeModels(model)
    return PageCondenser(models, "Condense.", 6000), models


async def test_condensed_page_keeps_only_verified_quotes_and_records_usage() -> None:
    prompts: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        first = messages[0]
        assert isinstance(first, ModelRequest)
        prompts.extend(
            str(part.content) for part in first.parts if isinstance(part, UserPromptPart)
        )
        digest = {"gist": ["A festival review."], "mentions": [VERIFIED, INVENTED]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, digest)])

    pages, models = condenser(FunctionModel(respond))
    deps = tool_deps()

    with capture_logs() as logs:
        text = await pages.condense(deps, URL, PAGE, TEXT, ["Hood", "Hood"])

    assert text is not None
    assert text.startswith("Title: Festival\n\nGist:\n  A festival review.")
    assert '- Hood — Diesel Bus · played · "Hood played"' in text
    assert "Bedhead" not in text
    assert json.loads(prompts[0]) == {"url": URL, "focus": ["Hood"], "text": TEXT}
    assert models.asked == [(None, True, None), (None, True, "low")]
    assert deps.state.usage["condense"].turns == 1
    assert deps.state.metrics.llm_calls == 1
    condensed = next(entry for entry in logs if entry["event"] == "page_condensed")
    assert (condensed["mentions"], condensed["dropped"]) == (1, 1)


async def test_page_without_verified_mentions_is_not_condensed() -> None:
    pages, _ = condenser(answer({"gist": ["Nothing"], "mentions": [INVENTED]}))

    assert await pages.condense(tool_deps(), URL, PAGE, TEXT, []) is None


async def test_failed_condensing_keeps_the_page_and_still_counts_usage() -> None:
    def broken(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError("model down")

    pages, _ = condenser(FunctionModel(broken))
    deps = tool_deps()

    with capture_logs() as logs:
        assert await pages.condense(deps, URL, PAGE, TEXT, []) is None

    failed = next(entry for entry in logs if entry["event"] == "page_condense_failed")
    assert failed["error"] == "RuntimeError"
    assert "condense" in deps.state.usage


async def test_hung_condensing_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    async def hung(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await asyncio.sleep(5)
        raise AssertionError

    monkeypatch.setattr(condenser_module, "CONDENSE_SECONDS", 0.05)
    pages, _ = condenser(FunctionModel(hung))

    assert await pages.condense(tool_deps(), URL, PAGE, TEXT, []) is None


async def test_condensing_reuse_is_private_and_refresh_recomputes() -> None:
    model = answer({"gist": ["Festival"], "mentions": [VERIFIED]})
    cache = MemoryCache()
    project = uuid4()
    pages = PageCondenser(FakeModels(model), "Condense.", 0, cache=cache)

    async def run(project_id: UUID, *, refresh: bool = False) -> tuple[str | None, int, int]:
        deps = tool_deps()
        with run_reuse(project_id, refresh=refresh, hit=deps.state.reused):
            found = await pages.condense(deps, URL, PAGE, TEXT, ["Hood"])
        return found, deps.state.metrics.llm_calls, deps.state.metrics.cache_hits

    found, first, misses = await run(project)
    assert found is not None
    assert (first, misses) == (1, 0)
    assert await run(project) == (found, 0, 1)
    assert await run(uuid4()) == (found, 1, 0)
    assert await run(project, refresh=True) == (found, 1, 0)
