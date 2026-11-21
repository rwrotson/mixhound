import pytest

from mixhound.models.domain import (
    DiscoveryListeningLink,
    DiscoveryResearchResult,
    DiscoverySource,
    DiscoveryTrack,
)
from mixhound.models.research import FoundLink, LinkSearchOutput
from mixhound.services.listening import followup_prompt, missing_links, proposed_links, seed_url

SPOTIFY = "https://open.spotify.com/track/3q7D4kfMcju2alVibiUAcz"


def track(
    artist: str = "The Coral",
    title: str = "In the Morning",
    qualifier: str | None = None,
) -> DiscoveryTrack:
    return DiscoveryTrack(
        artist=artist,
        title=title,
        version_qualifier=qualifier,
        verification="verified",
    )


def found(*links: tuple[str, str, str]) -> LinkSearchOutput:
    return LinkSearchOutput(
        links=[FoundLink(artist=artist, title=title, url=url) for artist, title, url in links],
    )


def test_followup_proposes_only_matching_recordings_on_playable_track_pages() -> None:
    original = DiscoveryResearchResult(results=[track()])
    missing = missing_links(original)
    assert missing == original.results
    assert "In the Morning" in followup_prompt(missing)
    assert not proposed_links(missing, found(("The Coral", "In the Morning (Live)", SPOTIFY)))
    assert not proposed_links(missing, found(("Other Band", "In the Morning", SPOTIFY)))
    assert not proposed_links(
        missing,
        found(
            (
                "The Coral",
                "In the Morning",
                "https://open.spotify.com/album/3q7D4kfMcju2alVibiUAcz",
            ),
        ),
    )
    assert not proposed_links(
        missing,
        found(("The Coral", "In the Morning", "https://example.org/track/1")),
    )
    proposals = proposed_links(missing, found(("The Coral", "In the Morning", SPOTIFY)))
    assert [(target, link.url, link.service) for target, link in proposals] == [
        (original.results[0], SPOTIFY, "Spotify"),
    ]
    assert proposals[0][1].reachable is None  # The coordinator verifies the page itself.


def test_followup_matches_transliterated_names() -> None:
    lead = track(artist="Самцы Дронта", title="Сумерки")
    lead.artist_alt, lead.title_alt = "Samtsi Dronta", "Twilight"
    url = "https://bferecords.bandcamp.com/track/03-twilight"
    proposals = proposed_links([lead], found(("Samtsi Dronta", "Twilight", url)))
    assert [link.url for _, link in proposals] == [url]


def test_unplayable_link_still_needs_a_followup() -> None:
    candidate = track()
    candidate.listening_links = [
        DiscoveryListeningLink(
            url="https://www.youtube.com/watch?v=abcdefghijk",
            service="YouTube",
            target_type="track",
            reachable=True,
            playback_available=False,
        ),
    ]
    assert missing_links(DiscoveryResearchResult(results=[candidate])) == [candidate]


def test_unverified_leads_also_get_a_listening_followup() -> None:
    lead = track(artist="Bryozone", title="Sub Nautica")
    lead.verification = "unverified"
    original = DiscoveryResearchResult(unverified_leads=[lead])
    assert missing_links(original) == [lead]


def listening(
    url: str, target: str = "track", reachable: bool | None = None
) -> DiscoveryListeningLink:
    return DiscoveryListeningLink.model_validate(
        {"url": url, "service": "any", "target_type": target, "reachable": reachable}
    )


def test_seed_url_prefers_listening_links_over_sources() -> None:
    candidate = track()
    candidate.sources = [
        DiscoverySource(
            url="https://music.apple.com/us/song/in-the-morning/1",
            source_type="apple",
            claim="track page",
            target_type="track",
        )
    ]
    candidate.listening_links = [listening(SPOTIFY)]
    assert seed_url(candidate) == SPOTIFY


@pytest.mark.parametrize(
    "link",
    [
        listening(SPOTIFY, reachable=False),
        listening("https://open.spotify.com/album/1", target="album"),
        listening("https://thecoral.bandcamp.com/track/in-the-morning"),
        listening("http://open.spotify.com/track/1"),
    ],
)
def test_seed_url_skips_dead_album_and_unsupported_pages(link: DiscoveryListeningLink) -> None:
    candidate = track()
    candidate.listening_links = [link]
    assert seed_url(candidate) is None


@pytest.mark.parametrize(
    ("target", "matches", "seed"),
    [("track", None, True), ("track", False, False), ("album", True, False)],
)
def test_seed_url_uses_track_sources_that_may_match(
    target: str, matches: bool | None, seed: bool
) -> None:
    url = "https://www.deezer.com/track/1"
    candidate = track()
    candidate.sources = [
        DiscoverySource.model_validate(
            {
                "url": url,
                "source_type": "deezer",
                "claim": "page",
                "target_type": target,
                "matches_recording": matches,
            }
        )
    ]
    assert seed_url(candidate) == (url if seed else None)
