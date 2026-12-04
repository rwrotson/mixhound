from uuid import uuid4

from mixhound.infrastructure.storage.memory import MemorySessions
from mixhound.memory.context import feedback_snapshot, run_history
from mixhound.models.domain import (
    DiscoveryRun,
    DiscoveryRunInput,
    DiscoverySession,
    DiscoveryTrack,
    FeedbackEvent,
)
from tests.fakes import FakeRuns


async def test_history_holds_every_other_run_and_its_tracks() -> None:
    session = DiscoverySession(name="Test")
    result, lead = DiscoveryTrack(artist="A", title="B"), DiscoveryTrack(artist="C", title="D")
    earlier = DiscoveryRun(
        session_id=session.id, input=DiscoveryRunInput(), results=[result], unverified_leads=[lead]
    )
    current = DiscoveryRun(session_id=session.id, input=DiscoveryRunInput())
    session.run_ids = [earlier.id, uuid4(), current.id]
    sessions = MemorySessions()
    await sessions.save(session)

    history = await run_history(sessions, FakeRuns(earlier, current), current)

    assert history.runs == [earlier]
    assert history.tracks == [result, lead]


def test_latest_mark_wins_and_snapshot_carries_it() -> None:
    features = {"tempo": 120.0}
    liked = DiscoveryTrack(artist="Liked", title="One", audio_features=features)
    off = DiscoveryTrack(artist="Off", title="Two", audio_features=features)
    noted = DiscoveryTrack(artist="Noted", title="Three")
    untouched = DiscoveryTrack(artist="Quiet", title="Four")
    session = DiscoverySession(name="Test")
    run = DiscoveryRun(
        session_id=session.id,
        input=DiscoveryRunInput(),
        status="completed",
        results=[liked, off, untouched],
        unverified_leads=[noted],
    )

    def event(track: DiscoveryTrack, **values: object) -> FeedbackEvent:
        return FeedbackEvent.model_validate({"run_id": run.id, "track_id": track.id, **values})

    session.feedback_events = [
        event(liked, action="rating", rating=1),
        event(liked, action="mark", weight=4, polarity="positive"),
        event(off, action="mark", weight=5, polarity="negative"),
        event(off, action="mark", polarity="neutral"),
        event(noted, action="comment", text="too slow"),
    ]

    snapshot = feedback_snapshot([run], session)

    (item,) = snapshot
    assert (item["artist"], item["polarity"], item["weight"]) == ("Liked", "positive", 4)
    assert item["audio"] == features


def test_snapshot_replays_interleaved_feedback_in_track_order() -> None:
    features = {"tempo": 106.0}
    rated = DiscoveryTrack(
        artist="Rated",
        title="Result",
        audio_features=features,
        version_qualifier="live",
        external_recording_id="recording-1",
        isrc="USABC2600001",
    )
    flagged = DiscoveryTrack(artist="Flagged", title="Lead", audio_features=features)
    skipped = DiscoveryTrack(artist="Skipped", title="Result")
    absent = DiscoveryTrack(artist="Absent", title="Result")
    session = DiscoverySession(name="Test")
    first = DiscoveryRun(
        session_id=session.id,
        input=DiscoveryRunInput(),
        results=[rated],
        unverified_leads=[flagged],
    )
    second = DiscoveryRun(session_id=session.id, input=DiscoveryRunInput(), results=[skipped])

    def event(track: DiscoveryTrack, **values: object) -> FeedbackEvent:
        return FeedbackEvent.model_validate({"run_id": first.id, "track_id": track.id, **values})

    session.feedback_events = [
        event(flagged, action="tags", tags=["old"]),
        event(rated, action="mark", polarity="positive", weight=2),
        event(absent, action="rating", rating=5),
        event(rated, action="comment", text="old reason"),
        event(skipped, action="skip", run_id=second.id),
        event(flagged, action="exclude"),
        event(rated, action="rating", rating=1, run_id=uuid4()),
        event(flagged, action="rating", rating=3),
        event(rated, action="skip"),
        event(flagged, action="comment", text="Omitted without a mark"),
        event(rated, action="comment", text="latest reason"),
        event(flagged, action="avoid_similar"),
        event(flagged, action="exclude", enabled=False),
        event(flagged, action="tags", tags=["latest"]),
    ]

    assert feedback_snapshot([first, second], session) == [
        {
            "artist": "Rated",
            "title": "Result",
            "polarity": "negative",
            "weight": 5,
            "reason": "latest reason",
            "excluded": False,
            "avoid_similar": False,
            "tags": [],
            "audio": features,
            "version_qualifier": "live",
            "external_recording_id": "recording-1",
            "isrc": "USABC2600001",
        },
        {
            "artist": "Flagged",
            "title": "Lead",
            "polarity": "neutral",
            "weight": None,
            "reason": None,
            "excluded": False,
            "avoid_similar": True,
            "tags": ["latest"],
            "audio": None,
        },
    ]
