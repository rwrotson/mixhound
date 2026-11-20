from mixhound.tools.notes import record_candidate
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
