from dataclasses import replace

import pytest

from mixhound.models.domain import DiscoveryReference, DiscoveryRunInput, DiscoveryTrack
from mixhound.services.evidence.requirements import Requirements
from mixhound.services.ports import (
    CatalogAttribute,
    CatalogCredit,
    CatalogEntity,
    CatalogEntityFacts,
    CatalogEntityType,
    CatalogRecording,
    CatalogRelation,
    CatalogSource,
    CatalogText,
)

BRIEF = (
    "Find electronic covers with female lead vocals at 60 to 90 BPM. "
    "Do not use compositions already represented by the references. "
    "Exclude Deek, Anika, HTRK covers, male vocals, and pop-style covers."
)
SOURCE = CatalogSource("musicbrainz", "https://musicbrainz.org/recording/fixture")
WORK = CatalogRelation(
    "cover_of",
    CatalogEntity(CatalogEntityType.WORK, "Old Song", artist="Original", year=1985),
    "recording",
    (SOURCE,),
)
DEEK = CatalogRelation(
    "label", CatalogEntity(CatalogEntityType.LABEL, "Deek Recordings"), "release", (SOURCE,)
)


def recording(*relations: CatalogRelation) -> CatalogRecording:
    return CatalogRecording(
        "Artist",
        "Cover",
        confirmed_by=("musicbrainz",),
        entity_facts=CatalogEntityFacts(
            CatalogEntity(CatalogEntityType.RECORDING, "Cover", artist="Artist"),
            (SOURCE,),
            relations=relations,
            credits=(CatalogCredit("Singer", "Female lead vocals", "recording", (SOURCE,)),),
            attributes=(CatalogAttribute("bpm", 75, (SOURCE,)),),
            texts=(CatalogText("label", "recording", "An electronic arrangement", (SOURCE,)),),
        ),
    )


@pytest.mark.parametrize(
    ("identity", "excerpt", "catalog_label", "expected"),
    [
        (("Other with Anika", "Original", "Another"), "", False, "Excluded performer Anika"),
        (("Other", "HTRK", "Another"), "", False, "Excluded HTRK cover"),
        (("HTRK with Other", "Original", "Another"), "", False, "Excluded HTRK cover"),
        (("Other", "Original", "Another"), "", True, "Excluded Deek label"),
        (("Other", "Original", "Another"), "Released on Deek", False, "Excluded Deek label"),
        (
            ("Other", "Original", "Another"),
            "Cheerful pop-style cover",
            False,
            "Excluded pop-style cover",
        ),
        (("Other", "Original", "Another"), "Male lead vocals", False, "Female lead vocals"),
        (("Other", "Original", "Another"), "Acoustic arrangement", False, "Electronic arrangement"),
        (
            ("Other", "Original", "Old Song"),
            "",
            False,
            "Composition already represented by a reference",
        ),
        (("Other", "Other", "Another"), "", False, "Cover must be by a different performer"),
        (("Other", "Original", "Another"), "Not a pop-style cover", False, None),
    ],
)
def test_constraints_reject_scoped_contradictions(
    identity: tuple[str, str, str],
    excerpt: str,
    catalog_label: bool,
    expected: str | None,
) -> None:
    request = DiscoveryRunInput(
        instructions=BRIEF,
        references=[DiscoveryReference(kind="manual", artist="Seed", title="Different Title")],
    )
    requirements = Requirements.from_input(request, [recording(WORK)])
    artist, original_artist, title = identity
    track = DiscoveryTrack(
        artist=artist,
        title="Cover",
        original_title=title,
        original_artist=original_artist,
    )
    assert (
        requirements.evaluate(
            track,
            recording(DEEK) if catalog_label else recording(),
            [excerpt],
            cover_confirmed=True,
        )
        == expected
    )
    assert track.missing_conditions == []


@pytest.mark.parametrize(
    ("brief", "year", "expected"),
    [
        ("The original song must be released in 1985.", 1985, None),
        ("The original song must be from 1980 to 1990.", 1985, None),
        ("The original song must be released after 1990.", 1985, "Requested original release era"),
        ("The original song must be by Original.", 1985, None),
        ("The original song must be by Someone Else.", 1985, "Requested original performer"),
    ],
)
def test_original_criteria_apply_to_the_documented_original(
    brief: str,
    year: int,
    expected: str | None,
) -> None:
    requirements = Requirements.from_input(DiscoveryRunInput(instructions=f"Find covers. {brief}"))
    track = DiscoveryTrack(
        artist="Other",
        title="Cover",
        original_title="Old Song",
        original_artist="Original",
        year=2020,
    )
    work = replace(WORK, target=replace(WORK.target, year=year))
    assert requirements.evaluate(track, recording(work), [], cover_confirmed=True) == expected
    assert track.missing_conditions == []


@pytest.mark.parametrize(
    ("pulse", "tempo", "missing", "contradiction"),
    [
        (0.2, 72, ["Requested BPM range"], None),
        (0.6, 72, [], None),
        (0.6, 100, [], "Requested BPM range"),
    ],
)
def test_bpm_requires_a_reliable_pulse_or_scoped_source(
    pulse: float,
    tempo: float,
    missing: list[str],
    contradiction: str | None,
) -> None:
    requirements = Requirements.from_input(DiscoveryRunInput(instructions="60-90 BPM"))
    track = DiscoveryTrack(
        artist="Other", title="Cover", audio_features={"tempo": tempo, "pulse": pulse}
    )
    assert requirements.evaluate(track, None, [], cover_confirmed=False) == contradiction
    assert track.missing_conditions == missing


def test_album_credits_and_artist_descriptions_cannot_supply_recording_traits() -> None:
    requirements = Requirements.from_input(DiscoveryRunInput(instructions=BRIEF))
    track = DiscoveryTrack(artist="Other", title="Cover")
    base = recording()
    assert base.entity_facts is not None
    broad = replace(
        base,
        entity_facts=replace(
            base.entity_facts,
            credits=(CatalogCredit("Singer", "Female lead vocals", "release", (SOURCE,)),),
            texts=(CatalogText("label", "artist", "An electronic arrangement", (SOURCE,)),),
            attributes=(),
        ),
    )
    assert requirements.evaluate(track, broad, [], cover_confirmed=False) is None
    assert track.missing_conditions == [
        "Documented cover and original work",
        "Female lead vocals",
        "Electronic arrangement",
        "Requested BPM range",
    ]


def test_original_description_does_not_supply_the_cover_arrangement_vocals_or_bpm() -> None:
    request = DiscoveryRunInput(
        instructions=(
            "Find electronic covers with female lead vocals at 60-90 BPM. "
            'The original song must be "Old Song". The original song must be released before 1990.'
        ),
    )
    requirements = Requirements.from_input(request)
    track = DiscoveryTrack(
        artist="Other", title="Cover", original_title="Old Song", original_artist="Original"
    )
    original = "The original song was released in 1985 and had electronic female vocals at 75 BPM."
    assert requirements.evaluate(track, None, [original], cover_confirmed=True) is None
    assert track.missing_conditions == [
        "Female lead vocals",
        "Electronic arrangement",
        "Requested BPM range",
    ]
    wrong_arrangement = "An instrumental arrangement, electronic and at 80 BPM."
    assert (
        requirements.evaluate(track, None, [original, wrong_arrangement], cover_confirmed=True)
        == "Female lead vocals"
    )
    track.original_title = "Different Song"
    assert (
        requirements.evaluate(
            track,
            None,
            [original, "Electronic female vocal arrangement, 80 BPM."],
            cover_confirmed=True,
        )
        == "Requested original composition"
    )


def test_unsupported_original_song_requirement_stays_visible_as_missing() -> None:
    condition = "original song must have charted in Japan"
    requirements = Requirements.from_input(
        DiscoveryRunInput(instructions=f"Find covers. The {condition}.")
    )
    track = DiscoveryTrack(
        artist="Other", title="Cover", original_title="Old Song", original_artist="Original"
    )
    assert requirements.evaluate(track, recording(WORK), [], cover_confirmed=True) is None
    assert track.missing_conditions == [condition]


def test_out_of_range_source_tempo_is_not_replaced_by_a_preferred_audio_estimate() -> None:
    requirements = Requirements.from_input(DiscoveryRunInput(instructions="60-90 BPM"))
    track = DiscoveryTrack(artist="A", title="B", audio_features={"pulse": 0.6, "tempo": 75})
    assert (
        requirements.evaluate(
            track, None, ["The recording varies from 50 to 80 BPM."], cover_confirmed=False
        )
        == "Requested BPM range"
    )
