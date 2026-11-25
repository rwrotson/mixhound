from pydantic import BaseModel

from mixhound.models.domain import (
    DiscoveryListeningLink,
    DiscoveryPath,
    DiscoveryReference,
    DiscoveryRun,
    DiscoveryRunInput,
    DiscoverySession,
    DiscoverySettings,
    DiscoverySource,
    DiscoveryTrack,
    FeedbackEvent,
    FeedbackState,
    RunMetrics,
)
from mixhound.models.requests import ReferenceIn
from mixhound.models.responses import (
    FeedbackEventOut,
    FeedbackStateOut,
    ListeningLinkOut,
    PathOut,
    ReferenceOut,
    ResultTrackOut,
    RunInputOut,
    RunMetricsOut,
    RunOut,
    SessionOut,
    SettingsOut,
    SourceOut,
)


def test_out_models_hide_only_internal_fields() -> None:
    public: set[tuple[type[BaseModel], type[BaseModel]]] = {
        (DiscoverySettings, SettingsOut),
        (DiscoveryReference, ReferenceOut),
        (FeedbackEvent, FeedbackEventOut),
        (DiscoveryListeningLink, ListeningLinkOut),
        (DiscoveryPath, PathOut),
        (RunMetrics, RunMetricsOut),
        (FeedbackState, FeedbackStateOut),
    }
    for stored, out in public:
        assert set(stored.model_fields) - set(out.model_fields) == {"version"}, out.__name__
        assert set(out.model_fields) <= set(stored.model_fields), out.__name__

    assert set(SessionOut.model_fields) - set(DiscoverySession.model_fields) == {"investigation_id"}
    assert set(RunOut.model_fields) - set(DiscoveryRun.model_fields) == {"investigation_id"}
    assert set(DiscoveryRunInput.model_fields) - set(RunInputOut.model_fields) == {
        "version",
        "repeat_investigation_ids",
    }

    assert set(DiscoverySource.model_fields) - set(SourceOut.model_fields) == {
        "version",
        "sonic_excerpt",
        "cover_quote",
    }
    assert set(SourceOut.model_fields) <= set(DiscoverySource.model_fields)

    assert set(DiscoveryTrack.model_fields) - set(ResultTrackOut.model_fields) == {
        "version",
        "audio_features",
        "artist_ids",
        "artist_credits",
    }
    assert set(ResultTrackOut.model_fields) <= set(DiscoveryTrack.model_fields)


def test_reference_input_takes_every_client_field() -> None:
    assert set(DiscoveryReference.model_fields) - set(ReferenceIn.model_fields) == {
        "version",
        "id",
        "created_at",
    }


def test_legacy_result_keeps_its_similarity_score() -> None:
    track = DiscoveryTrack.model_validate_json(
        '{"artist": "Low", "title": "Words", "similarity_score": 70}'
    )

    response = ResultTrackOut.model_validate(track)

    assert (response.similarity_score, response.llm_score, response.graph_score) == (70, None, None)
