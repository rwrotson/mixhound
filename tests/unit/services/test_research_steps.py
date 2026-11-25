from uuid import uuid4

import pytest

from mixhound.config import PACKAGED_SKILLS_DIR
from mixhound.infrastructure.cache import MemoryCache
from mixhound.infrastructure.skills import load_catalog
from mixhound.models.domain import (
    DiscoveryListeningLink,
    DiscoveryResearchResult,
    DiscoveryRun,
    DiscoveryRunInput,
    DiscoverySettings,
    DiscoverySource,
    DiscoveryTrack,
    SonicProfile,
)
from mixhound.models.research import (
    CoverQuoteVerdicts,
    FoundLink,
    LinkSearchOutput,
    ResearchCandidate,
    ResearchOutput,
)
from mixhound.services.budgets import DEPTH_BUDGETS
from mixhound.services.context import research_target
from mixhound.services.evidence.covers import catalog_cover_url
from mixhound.services.pages import PageInspector
from mixhound.services.ports import (
    CatalogEntity,
    CatalogEntityFacts,
    CatalogEntityType,
    CatalogLink,
    CatalogRecording,
    CatalogRelation,
    CatalogSource,
    FetchError,
)
from mixhound.services.reading import PageText
from mixhound.services.research import (
    FOLLOWUP_MAX_USD,
    MAX_FOLLOWUP_TRACKS,
    NOTES_REMINDER,
    ResearchError,
    ResearchSteps,
)
from mixhound.services.run_state import RunCancelledError, RunState
from mixhound.services.verification import ResultVerifier
from tests.fakes import FakeAgents, FakeCatalog, FakeFetch, Outcome, Reply
from tests.support.agentic import workspace
from tests.support.factories import candidate

SKILLS = load_catalog(PACKAGED_SKILLS_DIR)
PROFILE = SonicProfile(summary="Dusty, slow, brushed")


def run_state(*, cancelled: bool = False, **settings: object) -> RunState:
    session_id = uuid4()
    run = DiscoveryRun(
        session_id=session_id,
        input=DiscoveryRunInput(settings=DiscoverySettings.model_validate(settings)),
    )
    return RunState(run, cancelled=lambda: cancelled)


def steps(
    outcomes: dict[str, Outcome],
    pages: dict[str, Reply] | None = None,
    catalog: FakeCatalog | None = None,
) -> tuple[ResearchSteps, FakeAgents]:
    agents = FakeAgents(outcomes)
    verifier = ResultVerifier(
        catalog or FakeCatalog(), PageInspector(FakeFetch(pages or {})), MemoryCache()
    )
    return ResearchSteps(agents, verifier, SKILLS), agents


def output(*titles: str) -> ResearchOutput:
    return ResearchOutput(
        sonic_profile=PROFILE, candidates=[candidate(title=title) for title in titles]
    )


def notes(*titles: str) -> list[ResearchCandidate]:
    return [candidate(title=title) for title in titles]


async def test_research_runs_one_noted_call_within_the_run_limits() -> None:
    state = run_state(minutes=7, depth="deep", max_usd=4.0, model="test", reasoning_effort="low")
    research, agents = steps({"research": output("One")})

    answer = await research.orchestrate(state, "prompt", workspace()[0])

    assert [item.title for item in answer.candidates] == ["One"]
    call, prompt = agents.calls[0]
    assert prompt == "prompt" + NOTES_REMINDER
    assert (call.label, call.seconds, call.max_usd, call.model) == ("research", 420, 4.0, "test")
    assert call.reasoning_effort == "low"
    assert call.notes
    assert call.requests == DEPTH_BUDGETS["deep"].requests
    assert call.candidates == DEPTH_BUDGETS["deep"].candidates
    assert call.target == research_target(
        state.run.input.settings.desired_count, DEPTH_BUDGETS["deep"].candidates
    )
    assert call.min_searches == DEPTH_BUDGETS["deep"].searches
    assert "## Strategy runs" not in call.instructions
    assert not state.run.partial


@pytest.mark.parametrize(
    "code",
    ["timeout", "budget_exceeded", "limit_reached", "output_limit", "invalid_result"],
)
async def test_failed_research_falls_back_to_its_notes(code: str) -> None:
    state = run_state()
    research, _ = steps({"research": ResearchError(code, notes=notes("Kept"))})

    answer = await research.orchestrate(state, "prompt", workspace()[0])

    assert [item.title for item in answer.candidates] == ["Kept"]
    assert state.run.partial
    assert state.detail == code


@pytest.mark.parametrize(
    ("error", "cancelled"),
    [
        (ResearchError("timeout"), False),
        (ResearchError("invalid_result"), False),
        (ResearchError("timeout", notes=notes("Lost")), True),
    ],
)
async def test_research_failure_without_usable_notes_propagates(
    error: ResearchError, cancelled: bool
) -> None:
    state = run_state(cancelled=cancelled)
    research, _ = steps({"research": error})

    with pytest.raises(ResearchError) as caught:
        await research.orchestrate(state, "prompt", workspace()[0])

    assert caught.value is error
    assert not state.run.partial


def likely(title: str) -> DiscoveryTrack:
    return DiscoveryTrack(artist="Low", title=title, similarities=["Slow"], similarity_score=60)


async def test_followup_verifies_proposed_pages_of_likely_results() -> None:
    state = run_state(helper_model="cheap", helper_reasoning_effort="low")
    words, unlikely = likely("Words"), DiscoveryTrack(artist="Low", title="Shame")
    state.confirmed.add(words.id)
    page = "https://low.bandcamp.com/track/words"
    research, agents = steps(
        {
            "listening": LinkSearchOutput(
                links=[
                    FoundLink(artist="Low", title="Words", url=page),
                    FoundLink(artist="Low", title="Shame", url=page),
                ]
            )
        },
        {"low.bandcamp.com/track/words": b"<html><body>Low - Words</body></html>"},
    )
    result = DiscoveryResearchResult(results=[words], unverified_leads=[unlikely])

    await research.followup(state, result)

    call, prompt = agents.calls[0]
    assert (call.label, call.model, call.reasoning_effort, call.helper) == (
        "listening",
        "cheap",
        "low",
        True,
    )
    assert call.max_usd == FOLLOWUP_MAX_USD
    assert '"Words"' in prompt
    assert '"Shame"' not in prompt
    assert [link.url for link in words.listening_links] == [page]
    assert words.listening_links[0].reachable is True
    assert page in state.trusted_urls[words.id]
    assert unlikely.listening_links == []


async def test_followup_asks_for_at_most_fifteen_recordings() -> None:
    state = run_state()
    tracks = [likely(f"Song {number}") for number in range(MAX_FOLLOWUP_TRACKS + 3)]
    state.confirmed.update(track.id for track in tracks)
    research, agents = steps({"listening": LinkSearchOutput(links=[])})

    await research.followup(state, DiscoveryResearchResult(results=tracks))

    _, prompt = agents.calls[0]
    assert prompt.count('"artist": "Low"') == MAX_FOLLOWUP_TRACKS


async def test_followup_skips_results_with_enough_links_or_no_chance() -> None:
    state = run_state()
    covered = likely("Covered")
    covered.listening_links = [
        DiscoveryListeningLink(service=service, url=url, target_type="track", reachable=True)
        for service, url in [
            ("Bandcamp", "https://low.bandcamp.com/track/covered"),
            ("YouTube", "https://www.youtube.com/watch?v=abcdefghijk"),
        ]
    ]
    state.confirmed.add(covered.id)
    research, agents = steps({})

    await research.followup(
        state, DiscoveryResearchResult(results=[covered, DiscoveryTrack(artist="A", title="B")])
    )

    assert agents.calls == []


async def test_followup_asks_only_for_results_the_streaming_pages_did_not_cover() -> None:
    state = run_state()
    seeded, bare = likely("Words"), likely("Shame")
    spotify = "https://open.spotify.com/track/words"
    seeded.listening_links = [
        DiscoveryListeningLink(service="Spotify", url=spotify, target_type="track")
    ]
    state.confirmed.update({seeded.id, bare.id})
    catalog = FakeCatalog(
        by_url={
            spotify: CatalogRecording(
                artist="Low",
                title="Words",
                links=(
                    CatalogLink("odesli", "https://low.bandcamp.com/track/words", "track"),
                    CatalogLink("odesli", "https://www.youtube.com/watch?v=abcdefghijk", "track"),
                ),
            )
        }
    )
    research, agents = steps({"listening": LinkSearchOutput(links=[])}, catalog=catalog)

    await research.followup(state, DiscoveryResearchResult(results=[seeded, bare]))

    _, prompt = agents.calls[0]
    assert '"Shame"' in prompt
    assert '"Words"' not in prompt


async def test_followup_skips_the_model_when_streaming_pages_cover_every_result() -> None:
    state = run_state()
    track = likely("Words")
    spotify = "https://open.spotify.com/track/words"
    track.listening_links = [
        DiscoveryListeningLink(service="Spotify", url=spotify, target_type="track")
    ]
    state.confirmed.add(track.id)
    links = (
        CatalogLink("odesli", "https://low.bandcamp.com/track/words", "track"),
        CatalogLink("odesli", "https://www.youtube.com/watch?v=abcdefghijk", "track"),
    )
    catalog = FakeCatalog(by_url={spotify: CatalogRecording("Low", "Words", links=links)})
    research, agents = steps({}, catalog=catalog)

    await research.followup(state, DiscoveryResearchResult(results=[track]))

    assert agents.calls == []
    assert len(track.listening_links) == 3


async def test_failed_followup_leaves_results_alone_unless_cancelled() -> None:
    track = likely("Words")
    research, _ = steps({"listening": ResearchError("timeout")})
    state = run_state()
    state.confirmed.add(track.id)
    await research.followup(state, DiscoveryResearchResult(results=[track]))
    assert track.listening_links == []

    cancelled = run_state(cancelled=True)
    cancelled.confirmed.add(track.id)
    with pytest.raises(RunCancelledError):
        await research.followup(cancelled, DiscoveryResearchResult(results=[track]))


async def test_confirmed_link_cache_skips_the_followup_model() -> None:
    urls = (
        ("Bandcamp", "https://low.bandcamp.com/track/words", "low.bandcamp.com/track/words"),
        ("Spotify", "https://open.spotify.com/track/words", "open.spotify.com/track/words"),
    )
    research, agents = steps({}, {site: b"<p>Low - Words</p>" for _, _, site in urls})
    original = run_state()
    original.research_context_id = uuid4()
    track = likely("Words")
    track.listening_links = [
        DiscoveryListeningLink(service=service, url=url, target_type="track")
        for service, url, _ in urls
    ]
    await research.verifier.confirm_links(original, DiscoveryResearchResult(results=[track]))

    next_run = run_state()
    next_run.research_context_id = uuid4()
    next_track = likely("Words")
    next_run.confirmed.add(next_track.id)
    await research.followup(next_run, DiscoveryResearchResult(results=[next_track]))

    assert not agents.calls
    assert len(next_track.listening_links) == 2


async def test_orchestrator_runs_with_both_skills_and_keeps_its_notes() -> None:
    state = run_state(minutes=5, max_usd=2.0)
    space, _, _ = workspace()
    research, agents = steps({"research": ResearchError("timeout", notes=notes("Kept"))})

    answer = await research.orchestrate(state, "prompt", space)

    assert [item.title for item in answer.candidates] == ["Kept"]
    assert state.run.partial
    call, prompt = agents.calls[0]
    assert prompt == "prompt" + NOTES_REMINDER
    assert (call.label, call.seconds, call.max_usd, call.notes) == ("research", 300, 2.0, True)
    assert call.instructions.startswith("# Discovery orchestration")
    assert "\n# Music similarity research" in call.instructions


COVER_URL = "https://example.org/release"
COVER_QUOTE = "On New Title, Performed By interprets Original Artist's Original Title."


def cover_track(quote: str = COVER_QUOTE) -> DiscoveryTrack:
    return DiscoveryTrack(
        artist="Performed By",
        title="New Title",
        version_qualifier="cover",
        original_artist="Original Artist",
        original_title="Original Title",
        researched=True,
        similarity_score=70,
        similarities=["Hazy phrasing"],
        sources=[
            DiscoverySource(
                url=COVER_URL,
                source_type="Label",
                claim="Sparse arrangement",
                target_type="album",
                reachable=True,
                matches_recording=True,
                cover_quote=quote,
            )
        ],
    )


async def test_cover_quotes_batch_only_observed_excerpts() -> None:
    state = run_state()
    cover = cover_track()
    second = cover_track()
    fabricated = cover_track("The label never printed this quote.")
    matches = CoverQuoteVerdicts(confirmed=[cover.id, second.id, fabricated.id])
    research, agents = steps(
        {"cover_quotes": matches}, {"example.org/release": f"<p>{COVER_QUOTE}</p>".encode()}
    )
    state.confirmed.update([cover.id, second.id, fabricated.id])

    assert await research.confirm_covers(state, [cover, second, fabricated]) == {
        cover.id,
        second.id,
    }
    [(call, prompt)] = agents.calls
    assert (call.requests, call.max_tokens, call.reasoning_effort) == (1, 1024, "low")
    assert str(fabricated.id) not in prompt


async def test_catalog_cover_survives_unavailable_helper() -> None:
    state = run_state()
    first, second = cover_track(), cover_track()
    entity = CatalogEntity(CatalogEntityType.RECORDING, "New Title", artist="Performed By")
    original = CatalogEntity(
        CatalogEntityType.RECORDING, "Original Title", artist="Original Artist"
    )
    relation = CatalogRelation(
        "cover_of", original, "recording", (CatalogSource("secondhandsongs", COVER_URL),)
    )
    state.recordings[first.id] = CatalogRecording(
        first.artist,
        first.title,
        entity_facts=CatalogEntityFacts(entity, (), relations=(relation,)),
    )
    state.confirmed.update([first.id, second.id])
    research, agents = steps(
        {"cover_quotes": ResearchError("timeout")},
        {"example.org/release": f"<p>{COVER_QUOTE}</p>".encode()},
    )

    assert await research.confirm_covers(state, [first]) == {first.id}
    assert not agents.calls
    assert await research.confirm_covers(state, [first, second]) == {first.id}
    [(call, _)] = agents.calls
    assert call.label == "cover_quotes"


async def test_cover_quotes_skip_spent_budget_and_unreachable_sources() -> None:
    state = run_state(max_usd=0.01)
    candidate = cover_track()
    state.confirmed.add(candidate.id)
    research, agents = steps({}, {"example.org/release": FetchError("unreachable")})

    state.metrics.cost_usd = 0.01
    assert not await research.confirm_covers(state, [candidate])
    state.metrics.cost_usd = 0
    assert not await research.confirm_covers(state, [candidate])
    candidate.sources[0].cover_quote = None
    assert not await research.confirm_covers(state, [candidate])
    assert not agents.calls


async def test_cover_quote_from_observed_page_must_name_the_original() -> None:
    state = run_state()
    candidate = cover_track()
    candidate.original_title = None
    state.pages[COVER_URL] = (COVER_URL, PageText(("Title: Performed By",), COVER_QUOTE))
    state.confirmed.add(candidate.id)
    research, agents = steps({})

    assert not await research.confirm_covers(state, [candidate])
    assert not agents.calls


def test_catalog_cover_requires_matching_attribution_and_provenance() -> None:
    cover = cover_track()
    entity = CatalogEntity(CatalogEntityType.RECORDING, "New Title", artist="Performed By")
    unrelated = CatalogEntity(CatalogEntityType.WORK, "Unrelated", artist="Original Artist")
    anonymous = CatalogEntity(CatalogEntityType.WORK, "Original Title")
    original = CatalogEntity(
        CatalogEntityType.RECORDING, "Original Title", artist="Original Artist"
    )
    relations = (
        CatalogRelation("remix_of", original, "recording", ()),
        CatalogRelation("cover_of", unrelated, "work", ()),
        CatalogRelation("cover_of", anonymous, "work", ()),
        CatalogRelation("cover_of", original, "recording", (CatalogSource("lastfm", COVER_URL),)),
        CatalogRelation("cover_of", original, "recording", (CatalogSource("secondhandsongs"),)),
    )
    recording = CatalogRecording(
        cover.artist, cover.title, entity_facts=CatalogEntityFacts(entity, (), relations=relations)
    )

    assert catalog_cover_url(cover, recording) is None
    cover.original_artist = None
    assert catalog_cover_url(cover, recording) is None
