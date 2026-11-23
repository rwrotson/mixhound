import asyncio

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage
from structlog.testing import capture_logs

from mixhound.agents.runner import PydanticResearchAgents
from mixhound.agents.telemetry import history_chars
from mixhound.models.domain import SonicProfile
from mixhound.models.research import ResearchSummary
from mixhound.services.ports import SearchHit
from mixhound.tools.deps import Toolbox
from tests.fakes import FakeCatalog, FakeFetch
from tests.support.agents import FakeSearch, call, tool_deps
from tests.unit.agents.test_runner import FakeModels

OUTPUT = ResearchSummary(sonic_profile=SonicProfile(summary="Hushed"), summary="Done.")


def test_history_chars_counts_prompts_results_answers_and_tool_calls() -> None:
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("abcd")]),
        ModelResponse(
            parts=[TextPart("xy"), ThinkingPart("ignored"), ToolCallPart("t", {"q": "z"})]
        ),
        ModelRequest(parts=[ToolReturnPart("t", "12345")]),
    ]

    assert history_chars(messages) == 4 + 2 + len('{"q":"z"}') + 5


async def test_requests_and_tool_results_are_logged_and_counted() -> None:
    state = tool_deps().state

    async def play(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            parts = [ToolCallPart("search_web", {"query": "low words"})]
        else:
            assert state.progress(600).tool_calls == {"search_web": 1}
            assert state.metrics.tool_calls == {}
            parts = [ToolCallPart(info.output_tools[0].name, OUTPUT.model_dump(mode="json"))]
        return ModelResponse(parts=parts, usage=RequestUsage(input_tokens=10, output_tokens=3))

    toolbox = Toolbox(FakeFetch({}), FakeCatalog(), FakeSearch([SearchHit("Title", "https://a")]))
    runner = PydanticResearchAgents(FakeModels(FunctionModel(play)), toolbox)
    with capture_logs() as logs:
        await runner.research(state, call(), "Find recordings.")

    requests = [entry for entry in logs if entry["event"] == "llm_request"]
    assert [
        (entry["step"], entry["input_tokens"], entry["output_tokens"]) for entry in requests
    ] == [
        (1, 10, 3),
        (2, 10, 3),
    ]
    assert requests[1]["history_chars"] > requests[0]["history_chars"]
    assert all(entry["call"] == "research" for entry in requests)
    results = [entry for entry in logs if entry["event"] == "tool_result"]
    assert [entry["tool"] for entry in results] == ["search_web"]
    assert state.metrics.tool_calls == {"search_web": 1}
    assert state.progress(600).tool_calls == {"search_web": 1}
    assert state.metrics.tool_chars["search_web"] == results[0]["chars"] > 0


async def test_live_tool_counts_accumulate_across_parallel_research_calls() -> None:
    async def play(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            parts = [ToolCallPart("search_web", {"query": "low words"})]
        else:
            parts = [ToolCallPart(info.output_tools[0].name, OUTPUT.model_dump(mode="json"))]
        return ModelResponse(parts=parts)

    toolbox = Toolbox(FakeFetch({}), FakeCatalog(), FakeSearch([SearchHit("Title", "https://a")]))
    runner = PydanticResearchAgents(FakeModels(FunctionModel(play)), toolbox)
    state = tool_deps().state
    await asyncio.gather(
        runner.research(state, call(label="traits"), "Find recordings."),
        runner.research(state, call(label="collaborators"), "Find recordings."),
    )
    assert state.progress(600).tool_calls == {"search_web": 2}
