import asyncio
from uuid import uuid4

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from mixhound.models.domain import SonicProfile
from mixhound.models.investigation_research import InvestigationResearch, ResearchStage
from mixhound.models.research import ResearchOutput
from mixhound.services.research import ResearchError
from mixhound.services.run_state import LlmUsage
from mixhound.tools.deps import Toolbox
from tests.fakes import FakeCatalog, FakeFetch
from tests.support.agentic import LOW, workspace
from tests.support.agents import call
from tests.support.factories import candidate
from tests.unit.agents.test_runner import (
    NOTE,
    PricedModel,
    agents,
    final,
    respond,
    tools,
)

PROFILE = SonicProfile(summary="Hushed").model_dump(mode="json")
DELEGATED = ResearchOutput(sonic_profile=SonicProfile(), candidates=[candidate(title="Far")])


async def test_orchestrator_seeds_delegates_and_verifies_through_its_tools() -> None:
    script, seen = respond(
        tools(
            ("lookup_reference", {"reference_id": str(LOW.id)}),
            ("delegate_research", {"strategy": "traits", "profile": PROFILE}),
        ),
        tools(
            ("graph_neighbors", {"node": str(LOW.id), "kind": "credit"}),
            ("expand", {"node": str(LOW.id)}),
        ),
        tools(NOTE),
        tools(("verify_candidates", {"notes": [1]})),
        final(),
    )
    runner, _ = agents(FunctionModel(script))
    space, _, fake = workspace(outcomes={"traits": DELEGATED})
    state = space.state

    answer = await runner.orchestrate(state, call(seconds=600), "Orchestrate.", space)

    assert answer.candidates == [candidate(title="Noted")]
    assert "<catalog_facts" in seen[1]
    assert "Strategy traits kept 1 candidates" in seen[1]
    assert "No matching neighbors" in seen[2]
    assert "Noted #1 (1 noted)." in seen[3]
    assert "#1 Fogh Depot" in seen[4]
    assert "Noted: not confirmed by the catalogs." in seen[4]
    assert "Clock: 0:00 of 10:00 used" in seen[4]
    assert space.delegated == {"traits": DELEGATED}
    assert [agent_call.label for agent_call, _ in fake.calls] == ["traits"]
    assert state.answers["research"] == answer.model_dump_json()
    assert state.counts["research"] == (2, 1)
    assert state.metrics.tool_calls["graph_neighbors"] == state.metrics.tool_calls["expand"] == 1
    assert state.metrics.tool_chars["graph_neighbors"] > 0


async def test_orchestrator_needs_web_search() -> None:
    runner, _ = agents(FunctionModel(respond(final())[0]))
    runner.toolbox = Toolbox(FakeFetch({}), FakeCatalog())
    space, _, _ = workspace()

    with pytest.raises(ResearchError) as caught:
        await runner.orchestrate(space.state, call(), "Orchestrate.", space)

    assert caught.value.code == "search_unavailable"


async def test_orchestrator_reminds_about_pending_catalog_research_once() -> None:
    bedhead = candidate(artist="Bedhead", title="Song")
    script, seen = respond(
        tools(("lookup_reference", {"reference_id": str(LOW.id)})),
        final(),
        tools(
            ("describe_recording", {"artist": "Duster", "title": "Song"}),
            ("record_candidate", {"candidate": bedhead.model_dump(mode="json")}),
        ),
        final(),
    )
    runner, _ = agents(FunctionModel(script))
    space, _, _ = workspace()

    answer = await runner.orchestrate(space.state, call(), "Orchestrate.", space)

    assert "Pending catalog research quota:" in seen[1]
    assert "Duster" in seen[1]
    assert "Bedhead" in seen[1]
    assert "Use describe_recording to check the pending catalog quota" in seen[2]
    assert "Pending catalog research quota:" not in seen[3]
    assert answer.candidates == [bedhead]
    assert space.state.metrics.tool_calls["describe_recording"] == 1


async def test_orchestrator_reuses_stage_evidence_without_delegating_again() -> None:
    seen_ref = str(uuid4())
    past = candidate(title="Unshown", closest_reference_ids=[seen_ref])
    artifact = InvestigationResearch(
        run_id=uuid4(),
        intent="earlier task",
        references={seen_ref: "metadata:low|words|"},
        stages=[
            ResearchStage(
                name="label_scene",
                complete=False,
                output=ResearchOutput(sonic_profile=SonicProfile(), candidates=[past]),
            )
        ],
    )
    script, seen = respond(
        tools(("reuse_candidate", {"handle": "none"})),
        tools(("reuse_candidate", {"handle": "p1"})),
        tools(("reuse_candidate", {"handle": "p1", "score": 81, "rationale": "Quiet vocals"})),
        tools(("reuse_candidate", {"handle": "p1", "score": 20, "rationale": "Changed"})),
        final(),
    )
    runner, _ = agents(FunctionModel(script))
    space, _, delegated = workspace(prior=[artifact])
    state = space.state

    answer = await runner.orchestrate(state, call(), "New task.", space)

    assert "label_scene, partial" in seen[0]
    assert "Unknown prior research handle" in seen[1]
    assert "Supply a current score" in seen[2]
    assert "Already reused" in seen[4]
    assert answer.candidates[0].similarity_score == 81
    assert answer.candidates[0].closest_reference_ids == [str(LOW.id)]
    assert answer.candidates[0].sources == past.sources
    assert not delegated.calls
    assert state.metrics.cache_hits == 1
    assert state.metrics.llm_calls == 1


@pytest.mark.parametrize("has_note", [True, False])
async def test_cancelled_agent_keeps_interim_research_notes(has_note: bool) -> None:
    calls = 0

    async def cancel_after_note(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if has_note and calls == 1:
            return tools(NOTE)(info)
        raise asyncio.CancelledError

    runner, _ = agents(FunctionModel(cancel_after_note))
    space, _, _ = workspace()
    with pytest.raises(asyncio.CancelledError):
        await runner.orchestrate(space.state, call(), "Orchestrate.", space)

    expected = {"research": [candidate(title="Noted")]} if has_note else {}
    assert space.state.draft_notes == expected


async def costly(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    response = tools(NOTE)(info)
    response.usage = RequestUsage(input_tokens=100_000)
    return response


async def test_spending_cap_covers_finished_delegated_researches() -> None:
    runner, _ = agents(PricedModel(costly, model_name="claude-sonnet-4-5"))
    space, _, _ = workspace()
    space.state.usage["traits"] = LlmUsage(cost_usd=0.3)

    with pytest.raises(ResearchError) as caught:
        await runner.orchestrate(space.state, call(max_usd=0.5), "Orchestrate.", space)

    assert caught.value.code == "budget_exceeded"
    assert space.state.usage["research"].turns == 1
