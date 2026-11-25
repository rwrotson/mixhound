from evals.pooled import Grade, SavedRun, _group_ids, _History, _measure, _recordings
from mixhound.models.domain import DiscoveryPath
from tests.support.evals import case, outcome, track


def test_pool_hides_provenance_and_scores_repeats_after_grading() -> None:
    inputs = case()
    original = track(
        "Performer",
        "First",
        album="Release",
        isrc="SHARED",
        discovery_paths=[
            DiscoveryPath(
                strategy="web",
                explanation="Cited in a mix",
                source_url="https://radio.example/mix",
            )
        ],
    )
    alias = track("Other spelling", "First", isrc="SHARED")
    follow_up = track("Performer", "Second", album="Release")
    runs = [
        SavedRun("covers", "baseline", 1, outcome(inputs, results=[original]).run, None),
        SavedRun("covers", "integrated", 1, outcome(inputs, results=[alias]).run, None),
        SavedRun("covers", "baseline", 2, outcome(inputs, results=[follow_up]).run, None),
    ]
    ids = _group_ids(runs)
    assert ids[original.id] == ids[alias.id]
    pool = list(_recordings(runs, ids))
    assert len(pool) == 2
    assert set(pool[0]) == {"case", "id", "credits_and_recordings", "evidence", "preview_bpms"}
    assert "radio.example" not in str(pool)

    grades = {ids[original.id]: Grade(relevance="pass"), ids[follow_up.id]: Grade(relevance="pass")}
    history = _History()
    initial = _measure(runs[0], ids, grades, history)
    second = _measure(runs[2], ids, grades, history)
    assert initial["sole_discovery_sources_new_relevant"] == {"radio.example": 1}
    assert initial["precision_at_10_confirmed"] == 0.1
    assert second["new_relevant_recordings"] == 1
    assert second["new_relevant_artists"] == 0
    assert second["tracks_with_prior_releases"] == 1
