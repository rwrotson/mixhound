import asyncio
from dataclasses import replace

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
from mixhound.services.run_trace import RunTrace, TraceEvent, trace_scope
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
    events: list[TraceEvent] = []

    def submit(event: TraceEvent) -> bool:
        events.append(event)
        return True

    trace = RunTrace(str(state.run.id), submit, "trace-id")
    with capture_logs() as logs, trace_scope(trace):
        await runner.research(state, call(), "Find recordings.")

    model = [item for item in events if item.kind == "model.input"]
    assert len(model) == 2
    assert "Find recordings." in str(model[0].data["messages"])
    assert "https://a" in str(model[1].data["messages"])
    assert "search_web" in str(model[0].data["tools"])
    tool = next(item for item in events if item.kind == "tool.start")
    agent = next(item for item in events if item.kind == "agent.start")
    assert tool.parent == agent.operation
    result_event = next(item for item in events if item.kind == "tool.result")
    assert result_event.operation == tool.operation
    assert "https://a" in str(result_event.data["result"])
    assert any(item.kind == "output.validation.end" for item in events)
    assert trace.lost == 0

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


async def test_parallel_agent_requests_archive_the_compacted_context() -> None:
    responses = 0
    events: list[TraceEvent] = []

    def submit(event: TraceEvent) -> bool:
        events.append(event)
        return True

    async def play(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal responses
        turns = sum(isinstance(message, ModelResponse) for message in messages)
        if turns < 8:
            parts = [ToolCallPart("search_web", {"query": f"look {turns}"})]
        else:
            parts = [ToolCallPart(info.output_tools[0].name, OUTPUT.model_dump(mode="json"))]
            responses += 1
        await asyncio.sleep(0)
        return ModelResponse(parts=parts)

    toolbox = Toolbox(FakeFetch({}), FakeCatalog(), FakeSearch([SearchHit("Title", "https://a")]))
    runner = PydanticResearchAgents(FakeModels(FunctionModel(play)), toolbox)
    state = tool_deps().state
    trace = RunTrace(str(state.run.id), submit, "trace-id")
    with trace_scope(trace):
        await asyncio.gather(
            runner.research(state, replace(call(label="traits"), requests=9), "Trait prompt"),
            runner.research(
                state, replace(call(label="collaborators"), requests=9), "Collaborator prompt"
            ),
        )
    assert responses == 2
    assert trace.lost == 0
    agents = [item for item in events if item.kind == "agent.start"]
    assert len(agents) == 2
    for agent, prompt in zip(agents, ("Trait prompt", "Collaborator prompt"), strict=True):
        calls = {
            item.operation
            for item in events
            if item.kind == "model.start" and item.parent == agent.operation
        }
        requests = [
            item for item in events if item.kind == "model.input" and item.operation in calls
        ]
        assert len(requests) == 9
        assert prompt in str(requests[-1].data["messages"])
        assert "[compacted]" in str(requests[-1].data["messages"])
        assert "[compacted]" not in str(requests[0].data["messages"])
