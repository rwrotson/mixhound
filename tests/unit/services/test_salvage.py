from mixhound.services.salvage import partial_message, salvaged_output, stop_reason

POOL: list[dict[str, object]] = [
    {
        "artist": "Low",
        "title": "Words",
        "via": "lastfm similar track of Duster — Inside Out",
        "reference_id": "ref-1",
        "url": "https://www.last.fm/music/Low/_/Words",
    },
    {"artist": "Low", "title": "words"},
    {"artist": "Codeine", "title": None, "via": "similar artist"},
    {"artist": "Bedhead", "title": "Bedside Table", "url": "not a url"},
]


def test_salvage_lists_described_recordings_before_the_pool_once_each() -> None:
    output = salvaged_output("timeout", [("Duster", "Stars", None), ("Low", "Words", None)], POOL)

    assert output is not None
    assert [(item.artist, item.title) for item in output.candidates] == [
        ("Duster", "Stars"),
        ("Low", "Words"),
        ("Bedhead", "Bedside Table"),
    ]
    assert all(not item.researched and item.confidence == "low" for item in output.candidates)
    assert all(item.differences[0].startswith("Not researched:") for item in output.candidates)
    bedhead = output.candidates[2]
    assert bedhead.sources == []
    assert bedhead.discovery_paths == []


def test_pool_lead_keeps_its_path_source_and_reference() -> None:
    output = salvaged_output("timeout", [], POOL[:1])

    assert output is not None
    lead = output.candidates[0]
    assert lead.closest_reference_ids == ["ref-1"]
    assert [source.url for source in lead.sources] == ["https://www.last.fm/music/Low/_/Words"]
    assert lead.discovery_paths[0].explanation == "lastfm similar track of Duster — Inside Out"


def test_nothing_to_salvage() -> None:
    assert salvaged_output("timeout", [], [{"artist": "Codeine", "title": None}]) is None


def test_messages_name_the_reason() -> None:
    assert stop_reason("timeout") == "the research ran out of time"
    assert stop_reason("new_code") == "new code"
    assert partial_message("limit_reached", "notes") == (
        "Research stopped early: a usage or request limit was reached. Partial results from notes."
    )
