import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from uuid import uuid4

import pytest

from mixhound.config import PACKAGED_SKILLS_DIR
from mixhound.infrastructure.cache import MemoryCache
from mixhound.infrastructure.skills import load_catalog
from mixhound.memory.context import RunHistory
from mixhound.models.domain import (
    DiscoveryReference,
    DiscoveryResearchResult,
    DiscoveryRun,
    DiscoveryRunInput,
    DiscoverySettings,
    DiscoveryTrack,
    SonicProfile,
)
from mixhound.models.research import (
    FoundLink,
    LinkSearchOutput,
    ResearchCandidate,
    ResearchOutput,
    ResearchPath,
    ResearchSource,
)
from mixhound.models.research_artifacts import (
    BranchYield,
    Exploration,
    ExplorationLead,
    Origin,
    ResearchRecord,
    ResearchStage,
)
from mixhound.models.responses import RunOut
from mixhound.models.scoring import ScoringWeights
from mixhound.services.agentic import ORCHESTRATION_NOTE, AgenticWorkspace
from mixhound.services.audio import AudioMatcher
from mixhound.services.context import exclusions_from_history
from mixhound.services.discovery import DiscoveryExecutor, _record_failure
from mixhound.services.evidence import ResearchEvidenceError, candidate_track
from mixhound.services.graph.build import RECORDING, admit, connects
from mixhound.services.graph.model import Evidence, Seed
from mixhound.services.pages import PageInspector
from mixhound.services.ports import (
    CatalogEntity,
    CatalogEntityFacts,
    CatalogEntityType,
    CatalogId,
    CatalogLead,
    CatalogPage,
    CatalogRecording,
    CatalogRelation,
    CatalogSource,
)
from mixhound.services.reading import PageText, parse_page
from mixhound.services.research import AgentCall, DelegateLimits, ResearchError, ResearchSteps
from mixhound.services.research_reuse import reference_keys
from mixhound.services.run_state import STAGE_ORDER, LlmUsage, RunState
from mixhound.services.run_trace import RunTrace, TraceEvent, trace_scope
from mixhound.services.seed import Seeder
from mixhound.services.verification import ResultVerifier
from tests.fakes import FakeAgents, FakeCatalog, FakeFetch, Outcome
from tests.support.factories import candidate

SKILLS = load_catalog(PACKAGED_SKILLS_DIR)
REVIEW = "https://reviews.example/low-words"
TRACK_PAGE = "https://low.bandcamp.com/track/words"
WORDS = CatalogRecording(
    artist="Low",
    title="Words",
    confirmed_by=("musicbrainz",),
    mbid="mbid-words",
    pages=(CatalogPage("musicbrainz", "https://musicbrainz.org/recording/mbid-words"),),
)
PAGES: dict[str, bytes | Exception | dict[str, object] | list[object]] = {
    "reviews.example/low-words": b"<html><body>Low - Words: slow, brushed, hushed.</body></html>",
    "low.bandcamp.com/track/words": b"<html><body>Low - Words</body></html>",
}


def words(**changes: object) -> ResearchOutput:
    changes.setdefault("similarity_score", 70)
    found = candidate(
        artist="Low",
        title="Words",
        sources=[
            ResearchSource(
                url=REVIEW, claim="Slow, brushed drums and hushed vocals", target_type="review"
            )
        ],
        **changes,
    )
    return ResearchOutput(sonic_profile=SonicProfile(summary="Hushed"), candidates=[found])


def discovery(
    outcomes: dict[str, Outcome],
    orchestration: Callable[[AgenticWorkspace], Awaitable[None]] | None = None,
    scoring: ScoringWeights | None = None,
) -> tuple[DiscoveryExecutor, FakeAgents]:
    agents = FakeAgents(outcomes, orchestration)
    catalog = FakeCatalog({("Low", "Words"): WORDS})
    verifier = ResultVerifier(catalog, PageInspector(FakeFetch(dict(PAGES))), MemoryCache())
    return (
        DiscoveryExecutor(
            Seeder(catalog, None),
            verifier,
            AudioMatcher(None),
            ResearchSteps(agents, verifier, SKILLS),
            scoring=scoring,
        ),
        agents,
    )


def run_state(*, cancelled: bool = False, **settings: object) -> RunState:
    run = DiscoveryRun(
        session_id=uuid4(),
        input=DiscoveryRunInput(settings=DiscoverySettings.model_validate(settings)),
    )
    return RunState(run, cancelled=lambda: cancelled)


HISTORY = RunHistory(runs=[], tracks=[])


async def test_shown_lead_is_only_repeated_as_first_verified_result() -> None:
    old_lead = DiscoveryTrack(artist="Low", title="Words")
    prior = DiscoveryRun(
        session_id=uuid4(),
        input=DiscoveryRunInput(),
        status="completed",
        unverified_leads=[old_lead],
    )
    history = RunHistory([prior], [old_lead])
    links = LinkSearchOutput(links=[])
    insufficient = words()
    insufficient.candidates[0].similarity_score = 15
    rejected = run_state()
    flow, _ = discovery({"research": insufficient, "listening": links})
    await flow.execute(rejected, history)
    assert not rejected.run.results
    assert not rejected.run.unverified_leads

    no_page = run_state()
    flow, _ = discovery({"research": words(), "listening": links})
    await flow.execute(no_page, history)
    assert not no_page.run.results
    assert not no_page.run.unverified_leads

    promoted = run_state()
    promoted.run.input.settings.exclude_previously_proposed_artists = True
    promoted.pages[TRACK_PAGE] = (TRACK_PAGE, parse_page(b"<title>Low - Words</title>"))
    output = words()
    output.candidates[0].sources.append(
        ResearchSource(url=TRACK_PAGE, claim="Track listing", target_type="track")
    )
    flow, _ = discovery({"research": output, "listening": links})
    await flow.execute(promoted, history)
    assert [track.title for track in promoted.run.results] == ["Words"]

    repeated = run_state()
    history = RunHistory([prior, promoted.run], [old_lead, *promoted.run.results])
    await flow.execute(repeated, history)
    assert not repeated.run.results
    assert not repeated.run.unverified_leads

    excluded = run_state()
    excluded.run.input.feedback = [{"artist": "Low", "title": "Words", "excluded": True}]
    await flow.execute(excluded, RunHistory([prior], [old_lead]))
    assert not excluded.run.results
    assert not excluded.run.unverified_leads


async def test_sonic_excerpt_diagnostic_does_not_change_catalog_confirmed_publication() -> None:
    output = words()
    source = output.candidates[0].sources[0]
    assert source.sonic_excerpt is None
    source.sonic_excerpt = "slow, brushed, hushed."
    outcomes: dict[str, Outcome] = {"research": output, "listening": LinkSearchOutput(links=[])}
    flow, _ = discovery(outcomes)
    with_page, without_page = run_state(), run_state()
    with_page.pages[REVIEW] = (REVIEW, parse_page(b"<p>Low - Words: slow, brushed, hushed.</p>"))

    matched = await flow.execute(with_page, HISTORY)
    missing = await flow.execute(without_page, HISTORY)

    for state in (with_page, without_page):
        (published,) = state.run.results
        assert (published.title, published.verification, published.similarity_score) == (
            "Words",
            "verified",
            70,
        )
        review = next(item for item in published.sources if item.url == REVIEW)
        assert review.matches_recording is None
        assert (
            "sonic_excerpt"
            not in RunOut.model_validate(state.run).model_dump()["results"][0]["sources"][0]
        )
    matched_excerpts, missing_excerpts = matched["sonic_excerpts"], missing["sonic_excerpts"]
    assert isinstance(matched_excerpts, dict)
    assert matched_excerpts["matched_tracks"] == 1
    assert isinstance(missing_excerpts, dict)
    assert missing_excerpts["skips"] == {"page_not_opened": 1}


async def test_confirmed_result_with_sonic_evidence_is_published() -> None:
    state = run_state(model="test")
    flow, agents = discovery(
        {
            "research": words(),
            "listening": LinkSearchOutput(
                links=[FoundLink(artist="Low", title="Words", url=TRACK_PAGE)]
            ),
        }
    )

    events: list[TraceEvent] = []

    def submit(event: TraceEvent) -> bool:
        events.append(event)
        return True

    with trace_scope(RunTrace(str(state.run.id), submit, "trace")):
        diagnostic = await flow.execute(state, HISTORY)

    run = state.run
    assert run.status == "completed"
    assert [track.title for track in run.results] == ["Words"]
    published = run.results[0]
    observations = [item.kind for item in events if item.data.get("candidate") == str(published.id)]
    assert "candidate.catalog" in observations
    assert "candidate.links" in observations
    assert "candidate.score" in observations
    assert "candidate.evidence_verdict" in observations
    assert observations[-1] == "candidate.disposition"
    assert events[-1].kind == "stage.end"
    assert published.verification == "verified"
    assert published.external_recording_id == "mbid:mbid-words"
    assert TRACK_PAGE in [link.url for link in published.listening_links]
    assert run.sonic_profile == SonicProfile(summary="Hushed")
    assert run.metrics is state.metrics
    assert run.finished_at is not None
    assert state.metrics.candidates == 1
    assert state.metrics.sonic_evidence == 1
    assert state.metrics.verified == 1
    assert state.metrics.llm_calls == 2
    assert set(state.metrics.stages) == set(STAGE_ORDER)
    assert diagnostic["stage"] == "completed"
    assert diagnostic["model"] == "test"
    assert diagnostic["answer"] == words().model_dump_json()
    assert "Words" in str(diagnostic["followup_answer"])
    assert "failure_code" not in diagnostic
    assert "strategy_answers" not in diagnostic
    assert "notes" not in diagnostic
    assert [call.label for call, _ in agents.calls] == ["research", "listening"]
    assert ORCHESTRATION_NOTE in agents.calls[0][1]


@pytest.mark.parametrize(
    ("audio", "weights", "expected"),
    [
        (40, ScoringWeights(), 73),
        (None, ScoringWeights(), 79),
        (40, ScoringWeights(llm_weight=0, graph_weight=0.5, audio_weight=0.5), 70),
    ],
)
async def test_discovery_publishes_combined_score_and_components(
    monkeypatch: pytest.MonkeyPatch, audio: int | None, weights: ScoringWeights, expected: int
) -> None:
    async def prepare(space: AgenticWorkspace) -> None:
        graph = space.expansion.graph
        root = admit(graph, CatalogEntity(RECORDING, "El Hace", artist="Idaho"), "ref")
        result = admit(
            graph,
            CatalogEntity(
                RECORDING,
                "Words",
                (CatalogId("musicbrainz_recording", "mbid-words"),),
                artist="Low",
            ),
            "ref",
        )
        assert root
        assert result
        graph.seeds["ref"] = Seed(root, "ref", 3, negative=False)
        connects(graph, root, result, "similar", Evidence("similar", "recording", ()))

    async def measure(
        state: RunState, result: DiscoveryResearchResult, preparation: object
    ) -> None:
        result.results[0].audio_similarity = audio

    state = run_state()
    flow, _ = discovery(
        {"research": words(), "listening": LinkSearchOutput(links=[])}, prepare, weights
    )
    monkeypatch.setattr(flow.audio_matcher, "compare", measure)
    await flow.execute(state, HISTORY)

    (published,) = RunOut.model_validate(state.run).results
    assert published.llm_score == 70
    assert published.graph_score == 100
    assert published.audio_similarity == audio
    assert published.similarity_score == expected


async def test_final_selection_checks_identity_and_audio_before_trimming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidates = [
        candidate(artist="Low", title="Words", similarity_score=80),
        candidate(artist="Low", title="Words Alternate Title", similarity_score=79),
        candidate(artist="Idaho", title="El Hace", similarity_score=70),
        candidate(artist="Codeine", title="Pea", similarity_score=68),
        candidate(artist="Bedhead", title="The Rest of the Day", similarity_score=65),
        candidate(artist="Excluded", title="Other Track", similarity_score=90),
    ]
    flow, _ = discovery(
        {"research": ResearchOutput(sonic_profile=SonicProfile(), candidates=candidates)}
    )
    catalog = FakeCatalog({("Low", "Words"): WORDS, ("Low", "Words Alternate Title"): WORDS})
    flow.verifier.catalog = catalog
    checked_audio: list[str] = []
    checked_sources: list[str] = []
    searched_links: list[str] = []

    async def measure(
        state: RunState, result: DiscoveryResearchResult, preparation: object
    ) -> None:
        for track in result.results:
            checked_audio.append(track.title)
            if track.artist == "Bedhead":
                track.audio_similarity = 100

    async def confirm_sources(state: RunState, result: DiscoveryResearchResult) -> None:
        checked_sources.extend(track.title for track in result.results)

    async def followup(state: RunState, result: DiscoveryResearchResult) -> None:
        searched_links.extend(track.title for track in result.results)

    monkeypatch.setattr(flow.audio_matcher, "compare", measure)
    monkeypatch.setattr(flow.verifier, "confirm_sources", confirm_sources)
    monkeypatch.setattr(flow.steps, "followup", followup)
    state = run_state(desired_count=1, excluded_artists=["Excluded"])
    events: list[TraceEvent] = []

    def submit(event: TraceEvent) -> bool:
        events.append(event)
        return True

    with trace_scope(RunTrace(str(state.run.id), submit, "trace")):
        await flow.execute(state, HISTORY)

    assert state.run.status == "completed"
    assert {title for _, _, title, _, _ in catalog.calls} == {
        "Words",
        "Words Alternate Title",
        "El Hace",
        "Pea",
        "The Rest of the Day",
    }
    assert checked_audio == ["Words", "El Hace", "Pea", "The Rest of the Day"]
    assert checked_sources == searched_links == ["Words", "El Hace", "The Rest of the Day"]
    assert [
        event.data["name"] if event.kind == "stage.start" else event.kind
        for event in events
        if (
            event.kind == "stage.start"
            and event.data["name"] in {"catalog", "audio", "independent_verification"}
        )
        or (event.kind == "candidate.screen" and event.data["reason"] == "Below research target")
    ] == [
        "catalog",
        "audio",
        "candidate.screen",
        "independent_verification",
    ]


@pytest.mark.parametrize(
    ("page_text", "qualifier", "graph_match", "found"),
    [
        ("Low — Words", None, None, 1),
        ("Low — Words (live)", None, None, 0),
        ("Low — Words (other remix)", "guest remix", None, 0),
        ("Low — Words (guest remix)", "guest remix", None, 1),
        ("Low — Words", None, "name", 0),
        ("Low — Words", None, "id", 0),
        ("Low — Words", None, "different_id", 1),
        ("Low — Words", None, "similar_artist_name", 1),
        (None, None, None, 0),
    ],
)
async def test_web_discovery_metrics_use_opened_pages_and_the_run_graph(
    page_text: str | None, qualifier: str | None, graph_match: str | None, found: int
) -> None:
    async def prepare(space: AgenticWorkspace) -> None:
        if page_text:
            space.state.pages["https://reviews.example/before-redirect"] = (
                REVIEW,
                parse_page(f"<body>{page_text}</body>".encode()),
            )
        if graph_match:
            identities = {
                "name": CatalogEntity(RECORDING, "Words", artist="Low"),
                "id": CatalogEntity(
                    RECORDING,
                    "Alternate Title",
                    (CatalogId("musicbrainz_recording", "mbid-words"),),
                ),
                "different_id": CatalogEntity(
                    RECORDING, "Words", (CatalogId("musicbrainz_recording", "other"),), artist="Low"
                ),
                "similar_artist_name": CatalogEntity(RECORDING, "Words", artist="Low Roar"),
            }
            assert admit(space.expansion.graph, identities[graph_match], "test")
        space.state.add_usage("research", LlmUsage(tool_calls={"search_web": 1, "expand": 2}))
        space.state.add_usage(
            "traits", LlmUsage(tool_calls={"fetch_page": 1, "record_candidate": 9})
        )
        space.state.add_usage("condense", LlmUsage(tool_calls={"search_web": 9}))

    state = run_state()
    flow, _ = discovery(
        {
            "research": words(
                version_qualifier=qualifier,
                discovery_paths=[
                    ResearchPath(strategy="web", explanation="Review", source_url=REVIEW)
                ],
            ),
            "listening": LinkSearchOutput(links=[]),
        },
        prepare,
    )

    diagnostic = await flow.execute(state, HISTORY)

    assert diagnostic["web_actions"] == {"numerator": 2, "denominator": 4, "share": 0.5}
    assert diagnostic["web_discoveries"] == {"numerator": found, "denominator": 1, "share": found}
    assert state.run.results[0].similarity_score == 70 + 5 * found


async def test_low_score_becomes_a_lead() -> None:
    state = run_state()
    flow, _ = discovery(
        {"research": words(similarity_score=20), "listening": LinkSearchOutput(links=[])}
    )

    diagnostic = await flow.execute(state, HISTORY)

    assert state.run.status == "completed"
    assert state.run.results == []
    assert [track.title for track in state.run.unverified_leads] == ["Words"]
    assert state.metrics.leads == 1
    # A lead below the publication threshold is not worth a link search.
    assert diagnostic["followup_answer"] == ""
    assert diagnostic["web_discoveries"] == {"numerator": 0, "denominator": 0, "share": None}


@pytest.mark.parametrize(
    ("error", "code", "detail"),
    [
        (ResearchError("timeout", "ran out"), "timeout", "ran out"),
        (ResearchEvidenceError("bad shape"), "invalid_result", "bad shape"),
        (RuntimeError("boom"), "process_failure", "RuntimeError: boom"),
    ],
)
async def test_failure_is_recorded_with_its_code(
    error: BaseException, code: str, detail: str
) -> None:
    state = run_state()
    flow, _ = discovery({"research": error})

    diagnostic = await flow.execute(state, HISTORY)

    assert state.run.status == "failed"
    assert state.run.failure_code == code
    assert state.run.failure_message == detail
    assert diagnostic["stage"] == "research"
    assert diagnostic["failure_code"] == code
    assert diagnostic["detail"] == detail


async def test_failure_without_detail_reports_its_code() -> None:
    state = run_state()
    flow, _ = discovery({"research": ResearchError("limit_reached")})

    await flow.execute(state, HISTORY)

    assert state.run.failure_message == "limit_reached"


@pytest.mark.parametrize("error", [ResearchError("timeout"), asyncio.CancelledError()])
async def test_run_cancelled_during_research_is_marked_cancelled(error: BaseException) -> None:
    cancel: list[bool] = []
    state = RunState(
        DiscoveryRun(session_id=uuid4(), input=DiscoveryRunInput()),
        cancelled=lambda: bool(cancel),
    )

    async def cancel_during_orchestration(workspace: AgenticWorkspace) -> None:
        cancel.append(True)

    flow, _ = discovery({"research": error}, cancel_during_orchestration)

    diagnostic = await flow.execute(state, HISTORY)

    assert state.run.status == "cancelled"
    assert state.run.failure_code is None
    assert diagnostic["stage"] == "cancelled"


async def test_run_cancelled_before_research_stops_at_the_first_stage() -> None:
    state = run_state(cancelled=True)
    flow, agents = discovery({})

    await flow.execute(state, HISTORY)

    assert state.run.status == "cancelled"
    assert agents.calls == []


async def test_history_excludes_earlier_recordings() -> None:
    state = run_state()
    earlier = DiscoveryRun(session_id=uuid4(), input=DiscoveryRunInput())
    earlier_output = words()
    flow, _ = discovery({"research": earlier_output, "listening": LinkSearchOutput(links=[])})
    first_state = run_state()
    await flow.execute(first_state, HISTORY)
    earlier.results = first_state.run.results

    await flow.execute(state, RunHistory(runs=[earlier], tracks=earlier.results))

    assert state.run.results == []
    assert any("Words" in item.title for item in state.rejections)
    assert state.exclusions.prior_artist_recordings.keys() == {"low"}


async def test_agentic_run_merges_delegated_answers_and_verifies_once() -> None:
    state = run_state(model="test")
    other = words().model_copy(update={"candidates": [candidate(artist="Duster", title="Echo")]})

    async def orchestrate(workspace: AgenticWorkspace) -> None:
        (report,) = await workspace.verify(words().candidates)
        assert report.confirmed
        await workspace.delegate("traits", SonicProfile(), "", DelegateLimits(60, 1.0))

    flow, agents = discovery(
        {"research": words(), "traits": other, "listening": LinkSearchOutput(links=[])},
        orchestrate,
    )

    diagnostic = await flow.execute(state, HISTORY)

    run = state.run
    assert run.status == "completed"
    assert [track.title for track in run.results] == ["Words"]
    assert [track.title for track in run.unverified_leads] == ["Echo"]
    assert state.metrics.candidates == 2
    assert state.metrics.overlap == 0
    assert [call.label for call, _ in agents.calls] == ["traits", "research", "listening"]
    orchestrator, prompt = agents.calls[1]
    assert "# Discovery orchestration" in orchestrator.instructions
    assert "# Music similarity research" in orchestrator.instructions
    assert "## Strategy runs" not in orchestrator.instructions
    assert ORCHESTRATION_NOTE in prompt
    assert '"candidate_pool": []' in prompt
    assert set(state.metrics.stages) == set(STAGE_ORDER)
    catalog = flow.verifier.catalog
    assert isinstance(catalog, FakeCatalog)
    assert sum(call[2] == "Words" for call in catalog.calls) == 1
    assert diagnostic["answer"] == words().model_dump_json()
    answers = diagnostic["strategy_answers"]
    assert isinstance(answers, dict)
    assert set(answers) == {"traits"}


async def test_cut_off_orchestrator_keeps_its_delegated_answers() -> None:
    state = run_state()

    async def orchestrate(workspace: AgenticWorkspace) -> None:
        await workspace.delegate("collaborators", SonicProfile(), "", DelegateLimits(60, 1.0))

    flow, _ = discovery(
        {
            "research": ResearchError("timeout"),
            "collaborators": words(),
            "listening": LinkSearchOutput(links=[]),
        },
        orchestrate,
    )

    await flow.execute(state, HISTORY)

    assert state.run.status == "completed"
    assert state.run.partial
    assert [track.title for track in state.run.results] == ["Words"]


async def test_orchestrator_failing_on_its_answer_keeps_its_delegated_answers() -> None:
    state = run_state()

    async def orchestrate(workspace: AgenticWorkspace) -> None:
        await workspace.delegate("collaborators", SonicProfile(), "", DelegateLimits(60, 1.0))

    flow, _ = discovery(
        {
            "research": ResearchError("output_limit"),
            "collaborators": words(),
            "listening": LinkSearchOutput(links=[]),
        },
        orchestrate,
    )

    await flow.execute(state, HISTORY)

    assert state.run.status == "completed"
    assert state.run.partial
    assert [track.title for track in state.run.results] == ["Words"]


async def test_failed_run_keeps_the_notes_in_its_diagnostic() -> None:
    state = run_state()
    state.notes["research"] = ['{"artist": "A", "title": "B"}']
    flow, _ = discovery({"research": ResearchError("auth_unavailable")})

    diagnostic = await flow.execute(state, HISTORY)

    assert state.run.status == "failed"
    assert diagnostic["notes"] == {"research": ['{"artist": "A", "title": "B"}']}


@pytest.mark.parametrize("code", ["timeout", "model_unavailable"])
async def test_orchestrator_failure_without_kept_answers_fails_the_run(code: str) -> None:
    state = run_state()
    flow, _ = discovery({"research": ResearchError(code)})

    await flow.execute(state, HISTORY)

    assert state.run.status == "failed"
    assert state.run.failure_code == code


async def test_research_cut_off_before_any_note_falls_back_to_what_it_looked_up() -> None:
    state = run_state()
    flow, _ = discovery(
        {
            "research": ResearchError("request_timeout", described=[("Low", "Words", None)]),
            "listening": LinkSearchOutput(links=[]),
        }
    )

    diagnostic = await flow.execute(state, HISTORY)

    run = state.run
    assert run.status == "completed"
    assert run.partial
    assert run.failure_code == "request_timeout"
    assert run.failure_message == (
        "Research stopped early: the model stopped responding. Partial results from "
        "recordings the research looked up and catalog leads, none of them researched."
    )
    tracks = run.results + run.unverified_leads
    assert [(track.title, track.researched) for track in tracks] == [("Words", False)]
    assert diagnostic["failure_code"] == "request_timeout"


async def test_research_cut_off_with_notes_names_why_it_stopped() -> None:
    state = run_state()
    flow, _ = discovery(
        {
            "research": ResearchError("budget_exceeded", notes=words().candidates),
            "listening": LinkSearchOutput(links=[]),
        }
    )

    await flow.execute(state, HISTORY)

    run = state.run
    assert (run.status, run.partial, run.failure_code) == ("completed", True, "budget_exceeded")
    assert run.failure_message is not None
    assert "the research's interim notes" in run.failure_message


async def test_cancelled_research_offers_no_fallback() -> None:
    state = run_state(cancelled=True)
    flow, _ = discovery({"research": ResearchError("timeout", described=[("Low", "Words", None)])})

    await flow.execute(state, HISTORY)

    assert state.run.status == "cancelled"
    assert not state.run.partial
    assert state.run.unverified_leads == []


@pytest.mark.parametrize("malformed", ["https://[broken", "https://example.org:invalid"])
async def test_malformed_research_urls_preserve_valid_leads_and_artist_exclusions(
    malformed: str,
) -> None:
    state = run_state(excluded_artists=["Codeine"])
    valid_path = ResearchPath(strategy="label", explanation="Shared label", source_url=REVIEW)
    output = words(
        similarity_score=15,
        discovery_paths=[
            valid_path.model_copy(update={"source_url": malformed}),
            valid_path,
        ],
        listening_urls=[malformed, TRACK_PAGE],
    )
    output.candidates[0].sources.append(
        ResearchSource(url=malformed, claim="Track listing", target_type="track")
    )
    output.candidates.append(candidate(artist="Codeine", title="D"))
    flow, _ = discovery(
        {
            "research": output,
            "listening": LinkSearchOutput(
                links=[FoundLink(artist="Low", title="Words", url=malformed)]
            ),
        }
    )

    await flow.execute(state, HISTORY)

    run = state.run
    assert (run.status, run.partial, run.failure_code) == ("completed", False, None)
    assert run.results == []
    [lead] = run.unverified_leads
    assert (lead.artist, lead.title) == ("Low", "Words")
    assert [path.source_url for path in lead.discovery_paths] == [REVIEW]
    assert REVIEW in {source.url for source in lead.sources}
    assert malformed not in {source.url for source in lead.sources}
    assert [link.url for link in lead.listening_links] == [TRACK_PAGE]
    assert {item.reason for item in state.rejections} >= {
        "Invalid discovery URL",
        "Excluded artist",
    }


async def test_failure_after_research_keeps_its_results_as_unverified_leads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = run_state()
    flow, _ = discovery({"research": words()})

    async def broken(*_: object) -> None:
        raise RuntimeError("catalog exploded")

    monkeypatch.setattr(flow.verifier, "confirm_catalog", broken)

    await flow.execute(state, HISTORY)

    run = state.run
    assert (run.status, run.failure_code, run.partial) == ("failed", "process_failure", True)
    assert run.results == []
    assert [track.title for track in run.unverified_leads] == ["Words"]
    assert run.failure_message is not None
    assert run.failure_message.endswith("Showing unverified partial results.")


def test_failure_before_research_offers_the_catalog_pool() -> None:
    state = run_state(excluded_artists=["Codeine"])
    state.pool = [
        {
            "artist": "Low",
            "title": "Words",
            "via": "lastfm similar track",
            "url": "https://[broken",
        },
        {"artist": "Codeine", "title": "D"},
    ]
    _record_failure(state, RuntimeError("boom"))

    run = state.run
    assert (run.status, run.partial) == ("failed", True)
    [lead] = run.unverified_leads
    assert (lead.artist, lead.title, lead.researched) == ("Low", "Words", False)
    assert lead.discovery_paths == []
    assert lead.sources == []


def test_failure_without_anything_to_keep_is_not_partial() -> None:
    state = run_state()
    _record_failure(state, RuntimeError("boom"))

    assert (state.run.status, state.run.partial) == ("failed", False)


def test_salvage_publishes_no_leads_when_screening_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    state = run_state(excluded_artists=["Codeine"])
    state.pool = [{"artist": "Low", "title": "Words"}, {"artist": "Codeine", "title": "D"}]

    def broken(*_: object) -> None:
        raise ValueError("bad")

    monkeypatch.setattr("mixhound.services.discovery.screen_research_result", broken)
    _record_failure(state, RuntimeError("boom"))

    assert (state.run.status, state.run.failure_code, state.run.partial) == (
        "failed",
        "process_failure",
        False,
    )
    assert state.run.unverified_leads == []


def test_previously_shown_leads_share_one_upgrade_slot() -> None:
    state = run_state()
    words_url = TRACK_PAGE
    other_url = "https://low.bandcamp.com/track/other"
    words_track = candidate_track(
        candidate(
            artist="Low",
            title="Words",
            sources=[
                ResearchSource(url=words_url, claim="Track listing", target_type="track"),
            ],
        ),
        set(),
    )
    other_track = candidate_track(
        candidate(
            artist="Low",
            title="Other",
            sources=[
                ResearchSource(url=other_url, claim="Track listing", target_type="track"),
            ],
        ),
        set(),
    )
    prior = DiscoveryRun(
        session_id=uuid4(),
        input=DiscoveryRunInput(),
        status="completed",
        unverified_leads=[
            DiscoveryTrack(artist="Low", title="Words"),
            DiscoveryTrack(artist="Low", title="Other"),
        ],
    )
    state.exclusions = exclusions_from_history(RunHistory([prior], prior.unverified_leads))
    state.pages[words_url] = (words_url, parse_page(b"<title>Low - Words</title>"))
    state.pages[other_url] = (other_url, parse_page(b"<title>Low - Other</title>"))

    assert state.history_rejection(words_track, "record_candidate") is None
    assert state.history_rejection(words_track, "final_verification") is None
    assert state.history_rejection(other_track, "record_candidate") == (
        "Previously shown lead: upgrade slot used"
    )
    assert (
        state.history_rejection(DiscoveryTrack(artist="Low", title="New"), "record_candidate")
        is None
    )


async def test_deep_routes_keep_independent_tracklist_discoveries() -> None:
    gabi = "https://www.nts.live/shows/breakfast/episodes/breakfast-gabi-17th-march-2025"
    fango = "https://www.fangoradio.com/shows/161/3150"
    reference = DiscoveryReference(
        kind="manual", artist="Carla dal Forno", title="Summertime Sadness"
    )
    ref_id = str(reference.id)
    state = run_state(depth="deep", minutes=4, max_usd=4.0)
    state.run.input.references = [reference]
    state.run.input.instructions = "Find electronic covers."
    fixtures = Path(__file__).parents[2] / "fixtures" / "deep"
    for name, url in (("gabi", gabi), ("fango", fango)):
        state.pages[url] = url, PageText((), (fixtures / f"{name}.txt").read_text())

    courtesy = candidate(
        artist="Courtesy",
        title="You're Not Alone",
        researched=False,
        closest_reference_ids=[ref_id],
        discovery_paths=[
            ResearchPath(strategy="web", explanation="Played with Carla dal Forno", source_url=gabi)
        ],
    )
    fango_lead = candidate(
        artist="feeo",
        title="Days pt.1",
        researched=False,
        discovery_paths=[
            ResearchPath(strategy="web", explanation="Played on Aquapolis", source_url=fango)
        ],
    )
    wrong_row = fango_lead.model_copy(update={"artist": "MORGANA"})
    snippet = fango_lead.model_copy(
        update={
            "title": "Only in a snippet",
            "discovery_paths": [
                ResearchPath(
                    strategy="web", explanation="Snippet", source_url="https://example.net/snippet"
                )
            ],
        }
    )
    executor, agents = discovery(
        {
            "free_web": ResearchOutput(
                sonic_profile=SonicProfile(), candidates=[fango_lead, wrong_row, snippet]
            ),
            "tracklists": ResearchOutput(
                sonic_profile=SonicProfile(), candidates=[courtesy, fango_lead]
            ),
            "credits": ResearchError("timeout"),
            "sonic_traits": ResearchOutput(sonic_profile=SonicProfile(), candidates=[]),
            "tracklists_extension": ResearchOutput(sonic_profile=SonicProfile(), candidates=[]),
        }
    )
    catalog = FakeCatalog(
        {
            ("Carla dal Forno", "Summertime Sadness"): CatalogRecording(
                artist="Carla dal Forno",
                title="Summertime Sadness",
                confirmed_by=("musicbrainz",),
                entity_facts=CatalogEntityFacts(
                    CatalogEntity(RECORDING, "Summertime Sadness", artist="Carla dal Forno"),
                    (CatalogSource("musicbrainz", None),),
                    relations=(
                        CatalogRelation(
                            "broadcast",
                            CatalogEntity(
                                CatalogEntityType.BROADCAST,
                                "The NTS Breakfast Show w/ GABI",
                                url=gabi,
                            ),
                            "recording",
                            (CatalogSource("nts", gabi),),
                        ),
                    ),
                ),
            )
        }
    )
    executor.seeder.catalog = catalog

    diagnostic = await executor.execute(state, HISTORY)

    assert state.run.status == "completed", diagnostic
    assert {track.artist for track in state.run.unverified_leads} == {"Courtesy", "feeo"}
    assert [call.label for call, _ in agents.calls] == [
        "free_web",
        "tracklists",
        "credits",
        "sonic_traits",
        "tracklists_extension",
    ]
    web, _ = agents.calls[0]
    assert (web.seconds, web.max_usd, web.requests) == (45, 0.75, 31)
    assert gabi in agents.calls[1][1]
    assert ref_id in agents.calls[1][1]
    assert catalog.calls[0][0] == "deep_covers"
    assert state.metrics.strategies["credits"].failed == "timeout"
    assert state.metrics.strategies["free_web"].requests == 2
    assert state.metrics.strategies["free_web"].new_candidates == 1
    assert state.metrics.strategies["tracklists"].new_candidates == 1
    assert state.deep_pool is not None
    origins = {item.artist: item.origins for item in state.deep_pool.recordings.values()}
    assert any(
        origin.url == gabi
        and origin.references == (ref_id,)
        and "Not Alone" in (origin.excerpt or "")
        for origin in origins["Courtesy"]
    )


def cover_recording(
    artist: str, title: str, *, original_year: int | None = 1984, ids: tuple[str, ...] = ()
) -> CatalogRecording:
    origin = CatalogSource("musicbrainz", "https://musicbrainz.org/work/original")
    return CatalogRecording(
        artist,
        title,
        confirmed_by=("musicbrainz",),
        artist_mbids=ids,
        entity_facts=CatalogEntityFacts(
            CatalogEntity(RECORDING, title, artist=artist),
            (origin,),
            relations=(
                CatalogRelation(
                    "cover_of",
                    CatalogEntity(
                        RECORDING,
                        title.partition(" (")[0],
                        artist="Original Artist",
                        year=original_year,
                    ),
                    "recording",
                    (origin,),
                ),
            ),
        ),
    )


async def test_deep_replaces_rejections_and_preserves_versions_and_missing_tempo() -> None:
    state = run_state(depth="deep", desired_count=2, max_usd=4.0)
    state.run.input.instructions = (
        "Find documented electronic covers with female lead vocals, 60\u201390 BPM. "
        "The original song must be released before 1990. Prefer dub, sparse and eerie."
    )

    def entry(
        title: str, version: str | None, text: str, artist: str = "New Performer"
    ) -> ResearchCandidate:
        url = f"https://reviews.example/{len(state.pages)}"
        qualified = f"{title} ({version})" if version else title
        state.pages[url] = (
            url,
            PageText((f"Title: {artist} — {qualified}", f"Description: {text}"), ""),
        )
        return candidate(
            artist=artist,
            title=title,
            version_qualifier=version,
            sources=[ResearchSource(url=url, claim=text, target_type="track")],
        )

    sound = "Female lead vocals and electronic arrangement, sparse dub with eerie harmonies"
    fast = entry("Fast", None, f"{sound} at 102 BPM")
    unknown = entry("Unknown", None, sound, "Unmeasured Performer")
    studio = entry("Different", None, f"{sound} at 74 BPM")
    live = entry("Different", "live", f"{sound} at 78 BPM")
    empty = ResearchOutput(sonic_profile=SonicProfile(), candidates=[])
    flow, _ = discovery(
        {
            "free_web": empty,
            "tracklists": empty.model_copy(update={"candidates": [fast, unknown, studio, live]}),
            "credits": empty,
            "sonic_traits": empty,
            "tracklists_extension": empty,
            "listening": LinkSearchOutput(links=[]),
        }
    )

    class Catalog(FakeCatalog):
        async def candidate(
            self, artist: str, title: str, *, version: str | None = None, isrc: str | None = None
        ) -> CatalogRecording | None:
            self.calls.append(("candidate", artist, title, version, isrc))
            return cover_recording(artist, f"{title} ({version})" if version else title)

    catalog = Catalog()
    flow.verifier.catalog = catalog
    saved: list[tuple[int, int]] = []

    async def checkpoint() -> None:
        saved.append((len(catalog.calls), len(state.exploration.provenance)))

    state.checkpoint = checkpoint
    diagnostic = await flow.execute(state, HISTORY)
    assert state.run.status == "completed", diagnostic
    assert [(item.title, item.version_qualifier) for item in state.run.results] == [
        ("Different", None),
        ("Different", "live"),
    ]
    assert state.run.results[0].original_artist == "Original Artist"
    assert state.run.results[0].artist_credits == ["new performer"]
    assert [item[2] for item in catalog.calls] == ["Fast", "Unknown", "Different", "Different"]
    assert (2, 4) in saved
    (lead,) = state.run.unverified_leads
    assert lead.title == "Unknown"
    (public_lead,) = RunOut.model_validate(state.run).unverified_leads
    assert public_lead.missing_conditions == ["Requested BPM range"]
    metrics = state.metrics.verification_routes["tracklists"]
    assert (
        metrics.found,
        metrics.unique,
        metrics.checked,
        metrics.rejected,
        metrics.published,
    ) == (
        4,
        4,
        4,
        2,
        2,
    )
    assert metrics.reasons["Requested BPM range"] == 1
    assert metrics.reasons["Missing evidence: Requested BPM range"] == 1


@pytest.mark.parametrize("repeat_setting", [False, True])
async def test_deep_checks_confirmed_artist_ids_across_solo_and_collaboration(
    repeat_setting: bool,
) -> None:
    state = run_state(
        depth="deep",
        desired_count=1,
        max_usd=4.0,
        exclude_previously_proposed_artists=repeat_setting,
    )
    state.run.input.instructions = (
        "Find related recordings." if repeat_setting else "No repeat artists."
    )
    previous = DiscoveryTrack(artist="Solo Performer", title="Prior", artist_ids=["same-id"])
    related = candidate(artist="Other Alias with Guest", title="Duet")
    new = candidate(artist="Newcomer", title="Fresh")
    empty = ResearchOutput(sonic_profile=SonicProfile(), candidates=[])
    for index, item in enumerate((related, new)):
        url = f"https://reviews.example/{index}"
        state.pages[url] = url, PageText((), f"{item.artist} — {item.title}, dark and sparse.")
        item.sources = [ResearchSource(url=url, claim="Dark and sparse", target_type="review")]
    flow, _ = discovery(
        {
            "free_web": empty,
            "tracklists": empty.model_copy(update={"candidates": [related, new]}),
            "credits": empty,
            "sonic_traits": empty,
            "tracklists_extension": empty,
            "listening": LinkSearchOutput(links=[]),
        }
    )
    flow.verifier.catalog = FakeCatalog(
        {
            (related.artist, related.title): CatalogRecording(
                related.artist,
                related.title,
                confirmed_by=("musicbrainz",),
                artist_mbids=("same-id",),
            ),
        }
    )
    diagnostic = await flow.execute(state, RunHistory([], [previous]))
    assert state.run.status == "completed", diagnostic
    assert [track.title for track in state.run.results] == ["Fresh"]
    assert state.metrics.verification_routes["tracklists"].reasons == {
        "Previously proposed credited performer": 1,
    }


async def test_deep_keeps_completed_batch_when_replacement_times_out() -> None:
    state = run_state(depth="deep", desired_count=2, max_usd=4.0)
    good, lead, timed_out = (
        candidate(title="Good"),
        candidate(artist="Unsigned", title="Lead"),
        candidate(artist="Replacement", title="Timed out"),
    )
    good.sources = [ResearchSource(url=REVIEW, claim="Sparse", target_type="review")]
    state.pages[REVIEW] = REVIEW, PageText((), f"{good.artist} — {good.title}, sparse.")
    empty = ResearchOutput(sonic_profile=SonicProfile(), candidates=[])
    flow, _ = discovery(
        {
            "free_web": empty,
            "tracklists": empty.model_copy(update={"candidates": [good, lead, timed_out]}),
            "credits": empty,
            "sonic_traits": empty,
            "tracklists_extension": empty,
            "listening": LinkSearchOutput(links=[]),
        }
    )

    class TimeoutCatalog(FakeCatalog):
        async def candidate(
            self, artist: str, title: str, *, version: str | None = None, isrc: str | None = None
        ) -> CatalogRecording | None:
            if title == "Timed out":
                raise TimeoutError
            return await super().candidate(artist, title, version=version, isrc=isrc)

    flow.verifier.catalog = TimeoutCatalog()
    diagnostic = await flow.execute(state, HISTORY)
    assert state.run.status == "completed", diagnostic
    assert state.run.partial
    assert state.run.failure_code == "timeout"
    assert [track.title for track in state.run.results] == ["Good"]
    assert [track.title for track in state.run.unverified_leads] == ["Lead"]
    assert state.metrics.verification_routes["tracklists"].reasons["Verification timed out"] == 1


async def test_deep_followup_prioritizes_unexpanded_branches_and_underrepresented_references() -> (
    None
):
    seen = DiscoveryReference(kind="manual", artist="Known", title="Prior Seed", priority=5)
    fresh = DiscoveryReference(kind="manual", artist="Overlooked", title="New Seed", priority=2)
    state = run_state(depth="deep", desired_count=1, max_usd=4.0)
    state.run.input.references = [seen, fresh]
    seen_key = reference_keys(state.run)[str(seen.id)]
    fresh_key = reference_keys(state.run)[str(fresh.id)]
    old_url = "https://radio.example/old"
    fresh_url = "https://radio.example/fresh"
    expanded = ExplorationLead("tracklists", "Already expanded", old_url, seen_key)
    searched = ExplorationLead("tracklists", "An exhausted search")
    repeated = ExplorationLead("tracklists", "A new direction from an old page", old_url, seen_key)
    waiting = ExplorationLead("tracklists", "Find a new curator", fresh_url, fresh_key)
    state.prior_exploration = [
        Exploration(
            leads=[expanded, searched, repeated, waiting],
            pages={old_url},
            queries={"an exhausted search"},
            expanded={expanded},
            provenance={
                "recording": {Origin("tracklists", (seen_key,), old_url, "Artist — Track")}
            },
            yields={"tracklists": (4, 1)},
        )
    ]
    old = candidate(
        artist="Saved Candidate",
        title="Unpublished",
        closest_reference_ids=[str(seen.id)],
        researched=False,
    )
    empty = ResearchOutput(sonic_profile=SonicProfile(), candidates=[])
    state.research_context_id = uuid4()
    state.prior_research = [
        ResearchRecord(
            run_id=uuid4(),
            intent="older",
            references={str(seen.id): seen_key},
            stages=[
                ResearchStage(
                    name="tracklists",
                    complete=False,
                    output=empty.model_copy(update={"candidates": [old]}),
                )
            ],
        ),
    ]
    outcome: dict[str, Outcome] = {
        "free_web": empty,
        "tracklists": empty,
        "credits": ResearchError("timeout"),
        "sonic_traits": empty,
        "tracklists_extension": empty,
    }
    flow, _ = discovery(outcome)

    class Explorer(FakeAgents):
        async def research(self, state: RunState, call: AgentCall, prompt: str) -> ResearchOutput:
            if call.label == "tracklists":
                state.visit_page(call.deep_route, fresh_url, fresh_url)
                assert state.deep_pool is not None
                assert state.deep_pool.next_step(
                    "tracklists", fresh_url, "Explore the curator's other shows"
                )
                staged = candidate(
                    artist="New Candidate",
                    title="Unverified",
                    researched=False,
                    closest_reference_ids=[str(fresh.id)],
                    discovery_paths=[
                        ResearchPath(
                            strategy="web",
                            explanation="Shown in the source",
                            source_url=fresh_url,
                        ),
                    ],
                )
                state.pages[fresh_url] = fresh_url, PageText((), "New Candidate — Unverified")
                self.outcomes[call.label] = empty.model_copy(update={"candidates": [staged]})
            return await super().research(state, call, prompt)

    agents = Explorer(outcome)
    flow.steps.agents = agents
    diagnostic = await flow.execute(state, HISTORY)
    assert state.run.status == "completed", diagnostic
    assert {track.title for track in state.run.unverified_leads} == {"Unpublished", "Unverified"}
    prompts = {call.label: prompt for call, prompt in agents.calls}
    assert expanded.direction not in prompts["tracklists"]
    assert searched.direction not in prompts["tracklists"]
    assert prompts["tracklists"].index(waiting.direction) < prompts["tracklists"].index(
        repeated.direction
    )
    assert waiting in state.exploration.expanded
    assert state.exploration.branch_yields == [BranchYield(waiting, 1, 1)]
    assert old_url in prompts["tracklists"]
    assert state.exploration.yields["tracklists"] == (1, 1)
    assert state.exploration.leads == [
        ExplorationLead("tracklists", "Explore the curator's other shows", fresh_url, fresh_key)
    ]
    assert state.reuse_counts["deep_candidates"] == 1
    assert state.metrics.verification_routes["credits"].reasons == {"timeout": 1}


@pytest.mark.parametrize("fallback", [True, False])
async def test_deep_catalog_fallback_preserves_lead_when_all_routes_fail(fallback: bool) -> None:
    state = run_state(depth="deep", max_usd=4.0)
    reference = DiscoveryReference(kind="manual", artist="Seed", title="Reference")
    state.run.input.references = [reference]
    flow, _ = discovery(
        dict.fromkeys(
            ("free_web", "tracklists", "credits", "sonic_traits", "sonic_traits_extension"),
            ResearchError("timeout"),
        )
    )
    if fallback:
        flow.seeder.catalog = FakeCatalog(
            {
                (reference.artist, reference.title): CatalogRecording(
                    reference.artist,
                    reference.title,
                    confirmed_by=("musicbrainz",),
                    leads=(
                        CatalogLead(
                            "lastfm_similar_tracks",
                            "New Performer",
                            "New Recording",
                            "musicbrainz",
                            "compilation",
                            "https://example.org/compilation",
                        ),
                    ),
                ),
            }
        )
    diagnostic = await flow.execute(state, HISTORY)
    if fallback:
        assert state.run.status == "completed", diagnostic
        assert state.run.partial
        assert state.run.failure_code == "no_route_candidates"
        assert [track.title for track in state.run.unverified_leads] == ["New Recording"]
        assert state.exploration.provenance
    else:
        assert state.run.status == "failed", diagnostic
        assert state.run.failure_code == "no_route_candidates"


async def test_deep_cancellation_keeps_retrieval_checkpoint() -> None:
    state = run_state(depth="deep", max_usd=4.0)
    empty = ResearchOutput(sonic_profile=SonicProfile(), candidates=[])
    flow, _ = discovery(
        {
            "free_web": empty,
            "tracklists": empty.model_copy(
                update={"candidates": [candidate(title="Already found")]}
            ),
            "credits": asyncio.CancelledError(),
        }
    )
    snapshots: list[Exploration] = []

    async def checkpoint() -> None:
        snapshots.append(state.exploration.model_copy(deep=True))

    state.checkpoint = checkpoint
    diagnostic = await flow.execute(state, HISTORY)
    assert state.run.status == "cancelled", diagnostic
    assert not state.run.results
    assert not state.run.unverified_leads
    assert snapshots[-1].provenance == snapshots[-2].provenance
    assert snapshots[-1].yields["tracklists"] == (1, 0)
    assert state.metrics.candidates == 0
