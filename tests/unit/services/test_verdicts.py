import pytest

from mixhound.models.domain import (
    DiscoveryResearchResult,
    DiscoveryRunInput,
    DiscoverySettings,
    DiscoverySource,
    DiscoveryTrack,
)
from mixhound.models.scoring import ScoringWeights
from mixhound.services.evidence import MIN_VERIFIED_SCORE, publish_result, score_tracks
from mixhound.services.graph.model import Graph

EVIDENCE = DiscoverySource(
    url="https://label.bandcamp.com/track/x",
    source_type="Bandcamp",
    claim="Tags: slowcore",
    target_type="track",
    reachable=True,
    matches_recording=True,
)


def track(artist: str, score: int = 70, **changes: object) -> DiscoveryTrack:
    values: dict[str, object] = {
        "artist": artist,
        "title": f"{artist} song {score}",
        "similarity_score": score,
        "similarities": ["Hazy"],
        "sources": [EVIDENCE],
    }
    values.update(changes)
    return DiscoveryTrack.model_validate(values)


def publish(
    *tracks: DiscoveryTrack, settings: DiscoverySettings, confirmed: set[object] | None = None
) -> tuple[DiscoveryResearchResult, list[tuple[str, str, str]]]:
    result = DiscoveryResearchResult(results=list(tracks))
    ids = {item.id for item in tracks} if confirmed is None else confirmed
    rejections = publish_result(result, DiscoveryRunInput(settings=settings), ids)  # type: ignore[arg-type]
    return result, [(item.artist, item.reason, item.action) for item in rejections]


@pytest.mark.parametrize(
    ("llm", "audio", "bonus", "expected"),
    [
        (80, 40, False, 72),
        (80, None, False, 80),
        (80, 0, False, 64),
        (None, 40, False, 40),
        (98, None, True, 100),
        (None, None, True, None),
    ],
)
def test_combined_score_uses_available_signals(
    llm: int | None, audio: int | None, bonus: bool, expected: int | None
) -> None:
    found = track("A", llm_score=llm, audio_similarity=audio)
    web_finds = {found.id} if bonus else set()

    assert score_tracks([found], Graph(), {}, web_finds, ScoringWeights()) == web_finds
    assert found.similarity_score == expected
    assert found.llm_score == llm
    assert found.graph_score is None


def test_per_artist_and_desired_count_limits_demote_and_drop() -> None:
    settings = DiscoverySettings(desired_count=2, max_per_artist=1)

    result, rejections = publish(
        track("A", 90),
        track("A", 80),
        track("B", 70),
        track("C", 60),
        settings=settings,
    )

    assert [(item.artist, item.similarity_score) for item in result.results] == [
        ("A", 90),
        ("B", 70),
    ]
    assert [(item.artist, item.similarity_score) for item in result.unverified_leads] == [("C", 60)]
    assert rejections == [
        ("A", "More recordings by this artist than allowed", "demoted"),
        ("C", "More verified results than requested", "demoted"),
        ("A", "More recordings by this artist than allowed", "dropped"),
    ]


def test_publication_uses_combined_similarity_to_fill_result_limit() -> None:
    stronger_model_score = track("A", llm_score=80, audio_similarity=10)
    stronger_combined_score = track("B", llm_score=75, audio_similarity=95)
    tracks = [stronger_model_score, stronger_combined_score]
    score_tracks(tracks, Graph(), {}, set(), ScoringWeights())

    result, _ = publish(*tracks, settings=DiscoverySettings(desired_count=1))

    assert [(item.artist, item.similarity_score) for item in result.results] == [("B", 79)]
    assert [(item.artist, item.similarity_score) for item in result.unverified_leads] == [("A", 66)]


def test_unconfirmed_weak_or_unexplained_candidates_stay_leads() -> None:
    unconfirmed = track("A")
    weak = track("B", MIN_VERIFIED_SCORE - 1)
    unexplained = track("C", similarities=[])
    unsourced = track("D", sources=[])
    claimed = track("E", verification="verified", sources=[])

    result, rejections = publish(
        unconfirmed,
        weak,
        unexplained,
        unsourced,
        claimed,
        settings=DiscoverySettings(),
        confirmed={weak.id, unexplained.id, unsourced.id, claimed.id},
    )

    assert result.results == []
    assert len(result.unverified_leads) == 5
    assert rejections == [("E", "Verified result lacks recording evidence", "demoted")]
    assert {item.verification for item in result.unverified_leads} == {"unverified"}


def test_cover_requires_its_own_evidence_after_identity_confirmation() -> None:
    candidate = track("A", version_qualifier="cover", original_artist="B", original_title="Song")
    result = DiscoveryResearchResult(results=[candidate])
    run_input = DiscoveryRunInput()

    publish_result(result, run_input, {candidate.id})
    assert result.results == []
    assert result.unverified_leads == [candidate]
    publish_result(result, run_input, {candidate.id}, covers={candidate.id})
    assert result.results == [candidate]
