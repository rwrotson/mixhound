import json

import pytest

from mixhound.models.research import PageDigest, PageMention
from mixhound.services.preparation import lead_artists
from mixhound.services.reading import (
    PageText,
    digest_text,
    focused_text,
    page_text,
    parse_page,
    verified_digest,
)

PAGE = b"""<html><head><title> Words  | Low </title>
<meta name="description" content="Single from the album.">
<script type="application/ld+json">{"@type": "MusicRecording", "name": "Words",
 "byArtist": {"name": "Low"}, "keywords": ["slowcore", "dream pop"], "duration": "PT5M"}</script>
<style>body { color: red }</style><script>alert(1)</script></head>
<body><nav>Home</nav><h1>Words</h1><p>Brushed   drums,
hushed vocals.</p><ul><li>tags:</li><li>slowcore</li></ul>&amp; more</body></html>"""


def test_page_text_keeps_metadata_and_visible_text() -> None:
    text = page_text(PAGE)

    assert text.startswith("Title: Words | Low\nDescription: Single from the album.\n")
    assert 'name: "Words"' in text
    assert 'byArtist: "Low"' in text
    assert 'keywords: ["slowcore", "dream pop"]' in text
    assert "duration" not in text
    assert "Brushed drums,\nhushed vocals." in text
    assert "slowcore" in text.split("\n\n", 1)[1]
    assert "& more" in text
    assert "alert" not in text
    assert "color: red" not in text


def test_page_text_reads_json_ld_graphs_and_skips_bad_blocks() -> None:
    graph = json.dumps({"@graph": [{"genre": "Ambient"}, "noise"]})
    page = (
        f'<script type="application/ld+json">{graph}</script>'
        '<script type="application/ld+json">{broken</script>'
        '<script type="application/ld+json">42</script><p>Body</p>'
    ).encode()

    assert page_text(page) == 'genre: "Ambient"\n\nBody'


def test_page_text_without_metadata_is_just_the_body() -> None:
    assert page_text(b"<p>Only text</p>") == "Only text"


def test_long_page_is_truncated() -> None:
    text = page_text(b"<p>" + b"word " * 100 + b"</p>", limit=50)

    assert len(text) <= 50 + len("\n[truncated]")
    assert text.endswith("\n[truncated]")


FILLER = "Unrelated prose about the venue and the weather that evening. " * 8
REVIEW = PageText(
    ("Title: Review",),
    "\n\n".join(
        [
            "Intro paragraph.",
            *[FILLER] * 10,
            "Then Duster played Inside Out to a hushed room.",
            *[FILLER] * 10,
            "1. Carissa's Wierd \u2013 Drunk With the Only Saint in Town\n2. Low \u2013 Words 4:21",
            *[FILLER] * 10,
        ]
    ),
)


def test_focused_page_keeps_header_named_paragraphs_and_tracklists() -> None:
    text = focused_text(REVIEW, ["duster"], target=1_000)

    assert text.startswith("Title: Review\n\nIntro paragraph.")
    assert "Then Duster played Inside Out" in text
    assert "1. Carissa's Wierd \u2013 Drunk" in text
    assert "[… 10 paragraphs without the focus names omitted]" in text
    assert text.endswith("without the focus names omitted]")
    assert len(text) < len(REVIEW.text()) / 4


def test_focused_page_fills_the_target_with_other_paragraphs_in_page_order() -> None:
    text = focused_text(REVIEW, [], target=2_000)

    assert text.count(FILLER.strip()) == 3
    assert "Then Duster" not in text
    assert "[… 18 paragraphs without the focus names omitted]" in text


def test_focused_page_ignores_short_names_and_matches_whole_words() -> None:
    page = PageText((), "\n\n".join(["Lowland drift.", "By Low."]))

    text = focused_text(page, ["Lo", "low"], target=0)

    assert "By Low." in text
    assert "Lowland" not in text


def test_page_within_the_target_is_returned_whole() -> None:
    page = parse_page(PAGE)

    assert focused_text(page, []) == page_text(PAGE)


@pytest.mark.parametrize(
    ("paragraph", "tracklist"),
    [
        ("A1 Intro\nA2 Words", True),
        ("Words 4:21", True),
        ("Low - Words\nA long line of prose without any marks at all", True),
        ("Prose here.\nMore prose.\nYet more prose.", False),
        ("Opened at 10:300 sharp", False),
    ],
)
def test_tracklist_paragraphs_are_kept(paragraph: str, tracklist: bool) -> None:
    page = PageText((), "\n\n".join([FILLER, paragraph]))

    assert (paragraph in focused_text(page, [], target=0)) is tracklist


def test_focused_page_is_capped() -> None:
    page = PageText((), "\n\n".join(["Duster " + FILLER] * 50))

    text = focused_text(page, ["Duster"], target=100, limit=500)

    assert text.endswith("\n[truncated]")


def test_lead_artists_are_distinct_names_of_the_pool() -> None:
    pool: list[dict[str, object]] = [{"artist": "Low"}, {"artist": "Low"}, {"artist": None}, {}]

    assert lead_artists(pool) == ["Low"]


SOURCE = "Then  Hood played “Diesel Bus”, a slow, bowed piece.\nCodeine closed."


def mention(artist: str, quote: str, **changes: object) -> PageMention:
    return PageMention.model_validate(
        {"artist": artist, "relation": "played", "quote": quote} | changes
    )


def test_verified_digest_keeps_mentions_whose_quote_is_on_the_page() -> None:
    digest = PageDigest(
        gist=["A live review."],
        mentions=[
            mention("Hood", 'hood played "diesel bus", a slow'),
            mention("Bedhead", "Bedhead opened"),
            mention("Codeine", "   "),
            mention(" ", "Codeine closed"),
        ],
    )

    verified = verified_digest(digest, SOURCE)

    assert [item.artist for item in verified.mentions] == ["Hood"]
    assert verified.gist == ["A live review."]


def test_digest_text_lists_mentions_under_the_header() -> None:
    digest = PageDigest(
        gist=[" A live review. ", "", "Two", "Three", "Four"],
        mentions=[
            mention("Hood", "Hood played", title="Diesel Bus"),
            mention("Codeine", "Codeine closed", relation=" "),
        ],
    )

    text = digest_text(("Title: Review",), digest, 9_000)

    assert text == (
        "Title: Review\n\nGist:\n  A live review.\n  Two\n  Three\n"
        "Mentions (quotes checked against the page):\n"
        '- Hood — Diesel Bus · played · "Hood played"\n'
        '- Codeine · "Codeine closed"\n'
        "[condensed from 9000 characters of page text]"
    )


def test_digest_without_gist_or_mentions() -> None:
    only = PageDigest(gist=[], mentions=[mention("Hood", "Hood played")])

    assert digest_text((), only, 10) == (
        "Mentions (quotes checked against the page):\n"
        '- Hood · played · "Hood played"\n[condensed from 10 characters of page text]'
    )
    assert digest_text((), PageDigest(gist=["Gist"], mentions=[]), 10) is None
