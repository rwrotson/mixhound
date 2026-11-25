from mixhound.infrastructure.cache import MemoryCache
from mixhound.models.domain import DiscoveryReference, DiscoveryRunInput, DiscoverySettings
from mixhound.services.audio import AudioAnalyzer
from mixhound.services.exclusions import Exclusions
from mixhound.services.identity import recording_key
from mixhound.services.ports import CatalogLead, CatalogRecording, LeadGroup, Preview
from mixhound.services.seed import LeadPool, Seeder, reference_leads
from tests.fakes import FakeCatalog, FakeDecoder, FakeFetch
from tests.support.factories import clicks


def lead(
    group: LeadGroup, artist: str, title: str | None = None, relation: str = "x"
) -> CatalogLead:
    return CatalogLead(group, artist, title, "Src", relation)


def reference(artist: str, title: str, **changes: object) -> DiscoveryReference:
    return DiscoveryReference.model_validate(
        {"kind": "manual", "artist": artist, "title": title, **changes}
    )


def test_pool_interleaves_references_and_respects_exclusions() -> None:
    first = reference("Fogh Depot", "Anticyclone")
    second = reference("Bohren", "Prowler")
    run_input = DiscoveryRunInput(
        references=[first, second],
        settings=DiscoverySettings(excluded_artists=["Blocked"]),
    )
    seeds = [
        (
            first,
            [
                [
                    CatalogLead(
                        "lb_radio", "Povarovo", f"Song {index}", "ListenBrainz", "recording"
                    )
                    for index in range(5)
                ],
                [
                    CatalogLead(
                        "lastfm_similar_tracks", "Blocked", "X", "Last.fm", "similar track"
                    ),
                    CatalogLead("lastfm_similar_artists", "Fogh Depot", None, "Last.fm", "similar"),
                ],
            ],
        ),
        (
            second,
            [
                [
                    CatalogLead("lastfm_similar_tracks", "Dale Cooper", "Prior", "Last.fm", "s"),
                    CatalogLead("lastfm_similar_tracks", "Dale Cooper", "Fresh", "Last.fm", "s"),
                ],
            ],
        ),
    ]
    exclusions = Exclusions(prior_keys=frozenset({recording_key("Dale Cooper", "Prior")}))
    pool = LeadPool(run_input, exclusions).interleave(seeds, limit=10)
    assert [(item["artist"], item["title"]) for item in pool] == [
        ("Povarovo", "Song 0"),
        ("Dale Cooper", "Fresh"),
        ("Povarovo", "Song 1"),
    ]
    assert pool[0]["reference_id"] == str(first.id)
    assert pool[0]["via"] == "ListenBrainz recording of Fogh Depot — Anticyclone"
    assert len(LeadPool(run_input, Exclusions()).interleave(seeds, limit=2)) == 2


def test_pool_excludes_reference_and_prior_artists_when_asked() -> None:
    first = reference("Low", "Words")
    run_input = DiscoveryRunInput(
        references=[first],
        settings=DiscoverySettings(
            exclude_reference_artists=True, exclude_previously_proposed_artists=True
        ),
    )
    seeds = [
        (
            first,
            [
                [
                    lead("lb_radio", "Low", "Other"),
                    lead("lb_radio", "Codeine", "D"),
                    lead("lb_radio", "Low", "Words"),
                    lead("lb_radio", "", "Nameless"),
                    lead("lb_radio", "Duster", "Inside Out"),
                ]
            ],
        )
    ]

    exclusions = Exclusions(prior_artist_recordings={"codeine": []})
    pool = LeadPool(run_input, exclusions).interleave(seeds, 10)

    assert [item["artist"] for item in pool] == ["Duster"]


async def test_seeder_collects_facts_and_leads_without_network() -> None:
    words = reference("Low", "Words", priority=5)
    catalog = FakeCatalog(
        {
            ("Low", "Words"): CatalogRecording(
                "Low",
                "Words",
                confirmed_by=("musicbrainz",),
                mbid="r1",
                artist_mbids=("m1",),
                tags={"musicbrainz": ("slowcore",), "lastfm": ("slowcore", "sad", "dream")},
                leads=(
                    lead("lastfm_similar_artists", "Ignored with an MBID"),
                    lead("lb_similar_artists", "Codeine"),
                    lead("musicbrainz_relations", "Alan Sparhawk", relation="member of band"),
                    lead("musicbrainz_relations", "Not a lead", relation="teacher"),
                ),
            )
        }
    )

    lookup = await Seeder(catalog, None).lookup(words)

    facts = lookup.facts
    assert (facts.mbid, facts.artist_mbids) == ("r1", ("m1",))
    assert facts.tags == ["slowcore", "sad", "dream"]
    assert [item.artist for group in reference_leads(lookup.recording) for item in group] == [
        "Codeine",
        "Alan Sparhawk",
    ]
    assert catalog.calls == [("reference", "Low", "Words", None, None)]


def test_lead_groups_follow_v1_order_and_caps() -> None:
    leads = (
        *(lead("musicbrainz_relations", f"Rel {i}", relation="collaboration") for i in range(8)),
        *(lead("lastfm_similar_artists", f"Fm {i}") for i in range(10)),
        *(lead("lastfm_similar_tracks", f"Track {i}", "T") for i in range(20)),
        lead("lb_radio", "Radio", "R"),
    )

    groups = reference_leads(CatalogRecording("Low", "Words", leads=leads))

    assert [group[0].artist for group in groups] == ["Track 0", "Fm 0", "Rel 0"]
    assert [len(group) for group in groups] == [15, 8, 6]


async def test_reference_audio_comes_from_the_first_preview_that_decodes() -> None:
    previews = (
        Preview("itunes", "https://music.apple.com/x", "https://audio.example/broken.m4a"),
        Preview("spotify", "https://open.spotify.com/track/1", "https://audio.example/ok.mp3"),
    )
    catalog = FakeCatalog({("Low", "Words"): CatalogRecording("Low", "Words", previews=previews)})
    fetch = FakeFetch({"audio.example/broken.m4a": b"broken", "audio.example/ok.mp3": b"ok"})
    decoder = FakeDecoder({b"broken": ValueError("bad"), b"ok": clicks(100)})
    words = reference("Low", "Words")

    lookup = await Seeder(catalog, AudioAnalyzer(fetch, decoder, MemoryCache())).lookup(words)

    facts = lookup.facts
    assert facts.audio is not None
    assert facts.preview_url == "https://open.spotify.com/track/1"


async def test_reference_without_previews_has_no_audio() -> None:
    catalog = FakeCatalog({("Low", "Words"): CatalogRecording("Low", "Words")})
    analyzer = AudioAnalyzer(FakeFetch({}), FakeDecoder(), MemoryCache())
    words = reference("Low", "Words")

    lookup = await Seeder(catalog, analyzer).lookup(words)

    assert lookup.facts.audio is None
    assert lookup.facts.preview_url is None
