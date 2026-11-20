from mixhound.models.domain import SonicProfile
from mixhound.models.research import ResearchSummary, ScoreChange
from mixhound.services.evidence import candidate_key, noted_output
from tests.support.factories import candidate


def summary(*changes: ScoreChange) -> ResearchSummary:
    return ResearchSummary(
        sonic_profile=SonicProfile(summary="Hushed"), summary="Found two.", changes=list(changes)
    )


def test_notes_are_ordered_researched_first_then_by_score() -> None:
    notes = [
        candidate(title="Seen", similarity_score=30, researched=False),
        candidate(title="Low", similarity_score=40),
        candidate(title="High", similarity_score=80),
        candidate(title="Unscored", similarity_score=None),
    ]

    noted = noted_output(notes)

    assert [item.title for item in noted.output.candidates] == ["High", "Low", "Unscored", "Seen"]
    assert noted.output.sonic_profile == SonicProfile()
    assert noted.unknown_changes == 0


def test_summary_changes_correct_and_drop_notes_by_number() -> None:
    notes = [candidate(title="A"), candidate(title="B"), candidate(title="C")]

    noted = noted_output(
        notes,
        summary(
            ScoreChange(note=1, similarity_score=90, confidence="high"),
            ScoreChange(note=2, drop=True),
            ScoreChange(note=3, confidence="low"),
            ScoreChange(note=9, similarity_score=10),
        ),
    )

    assert [
        (item.title, item.similarity_score, item.confidence) for item in noted.output.candidates
    ] == [("A", 90, "high"), ("C", 70, "low")]
    assert noted.output.sonic_profile.summary == "Hushed"
    assert noted.unknown_changes == 1
    assert notes[0].similarity_score == 70


def test_candidate_key_ignores_the_alternate_spelling() -> None:
    plain = candidate(artist="Кино", title="Группа крови")
    bracketed = candidate(artist="Кино (Kino)", title="Группа крови", artist_alt="Kino")

    assert candidate_key(plain) == candidate_key(bracketed)
    assert candidate_key(plain) != candidate_key(candidate(version_qualifier="Live"))
