from dataclasses import replace
from uuid import uuid4

import pytest

from mixhound.models.domain import (
    DiscoveryReference,
    DiscoveryRun,
    DiscoveryRunInput,
    DiscoverySettings,
)
from mixhound.models.research import ResearchPath
from mixhound.services.deep_pool import DeepPool
from mixhound.services.exclusions import Exclusions
from mixhound.services.identity import recording_key
from mixhound.services.reading import PageText
from mixhound.services.run_state import RunState
from mixhound.tools.notes import FINISH_HINT, record_candidate, record_next_step
from tests.support.agents import call, context, tool_deps
from tests.support.factories import candidate


def test_candidates_are_noted_up_to_the_cap() -> None:
    deps = tool_deps(agent_call=call(candidates=2))

    replies = [record_candidate(context(deps), candidate(title=title)) for title in "ABC"]

    assert replies[:2] == ["Noted #1 (1 noted).", "Noted #2 (2 noted)."]
    assert "limit reached" in replies[2]
    assert [note.title for note in deps.notes.values()] == ["A", "B"]
    assert deps.state.counts["research"] == (0, 2)


def test_recording_a_candidate_again_replaces_its_note_within_the_cap() -> None:
    deps = tool_deps(agent_call=call(candidates=2))
    ctx = context(deps)
    record_candidate(ctx, candidate(title="A"))
    record_candidate(ctx, candidate(title="B"))

    reply = record_candidate(ctx, candidate(title="A", similarity_score=88))

    assert reply == "Updated #1."
    assert [(note.title, note.similarity_score) for note in deps.notes.values()] == [
        ("A", 88),
        ("B", 70),
    ]
    assert deps.note(1) is deps.notes[next(iter(deps.notes))]
    assert deps.note(0) is None
    assert deps.note(3) is None


@pytest.mark.parametrize(("searches", "hinted"), [(3, True), (2, False)])
def test_new_notes_suggest_finishing_once_plentiful_varied_and_searched(
    searches: int, hinted: bool
) -> None:
    deps = tool_deps(agent_call=replace(call(candidates=5), target=2, min_searches=3))
    deps.calls["search_web"] = searches
    ctx = context(deps)

    replies = [
        record_candidate(ctx, candidate(artist=f"Artist {name}", title=name)) for name in "ABC"
    ]
    updated = record_candidate(ctx, candidate(artist="Artist C", title="C"))

    assert [reply.endswith(FINISH_HINT) for reply in replies] == [False, False, hinted]
    assert updated == "Updated #3."


REFERENCE = DiscoveryReference(kind="manual", artist="Duster", title="Inside Out")


@pytest.mark.parametrize(
    ("settings", "exclusions", "artist", "title", "reason"),
    [
        (
            DiscoverySettings(excluded_artists=["Fogh Depot"]),
            Exclusions(),
            "Fogh Depot",
            "A",
            "Excluded artist",
        ),
        (
            DiscoverySettings(year_from=2020),
            Exclusions(),
            "Fogh Depot",
            "A",
            "Outside requested year range",
        ),
        (DiscoverySettings(), Exclusions(), "Duster", "Inside Out", "Reference recording"),
        (
            DiscoverySettings(exclude_reference_artists=True),
            Exclusions(),
            "Duster",
            "Other",
            "Reference artist",
        ),
        (
            DiscoverySettings(),
            Exclusions(prior_keys=frozenset({recording_key("Fogh Depot", "A")})),
            "Fogh Depot",
            "A",
            "Previously proposed recording",
        ),
        (
            DiscoverySettings(exclude_previously_proposed_artists=True),
            Exclusions(prior_artist_recordings={"fogh depot": []}),
            "Fogh Depot",
            "B",
            "Previously proposed artist",
        ),
    ],
)
def test_excluded_candidates_are_refused_without_spending_the_cap(
    settings: DiscoverySettings, exclusions: Exclusions, artist: str, title: str, reason: str
) -> None:
    run_input = DiscoveryRunInput(references=[REFERENCE], settings=settings)
    state = RunState(DiscoveryRun(session_id=uuid4(), input=run_input), exclusions=exclusions)
    deps = tool_deps(agent_call=call(candidates=1), state=state)

    reply = record_candidate(context(deps), candidate(artist=artist, title=title))

    assert reply == f"Not noted: {reason}; the server never shows it. Look elsewhere."
    assert deps.notes == {}
    assert deps.room("record_candidate") == 1
    assert [(item.title, item.reason) for item in deps.state.rejections] == [(title, reason)]
    clean = candidate(artist="Bedhead", title="New", year=None)
    assert record_candidate(context(deps), clean) == "Noted #1 (1 noted)."


def test_deep_tools_ingest_opened_page_candidates_and_next_steps_immediately() -> None:
    deps = tool_deps(agent_call=replace(call(candidates=1), deep_route="free_web"))
    deps.state.deep_pool = pool = DeepPool()
    ctx = context(deps)
    url = "https://radio.example/show"
    final = "https://radio.example/archive/show"
    path = ResearchPath(strategy="web", explanation="Radio show", source_url=url)
    lead = candidate(artist="Courtesy", title="You're Not Alone", discovery_paths=[path])

    assert "matching opened page" in record_candidate(ctx, lead)
    assert "Open the source page" in record_next_step(ctx, url, "Find other shows by GABI")
    deps.state.pages[url] = final, PageText((), "Courtesy — You're Not Alone")
    assert record_candidate(ctx, lead) == "Noted #1 (1 noted)."
    assert record_next_step(ctx, url, "Find other shows by GABI") == "Next step saved."
    assert "repeated" in record_next_step(ctx, final, "Find other shows by GABI")
    assert pool.steps["free_web"] == [(final, "Find other shows by GABI")]
    assert list(pool.recordings) == [recording_key("Courtesy", "You're Not Alone")]
