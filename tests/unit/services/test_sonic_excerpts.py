import pytest

from mixhound.models.domain import DiscoverySource, DiscoveryTrack
from mixhound.services.evidence.excerpts import sonic_excerpt_report
from mixhound.services.reading import parse_page


@pytest.mark.parametrize(
    ("html", "target", "version", "excerpt", "expected"),
    [
        (b"<p>Low - Words: soft   vocals.</p>", "review", None, "soft vocals", "matched"),
        (b"<p>Low - Words: loud vocals.</p>", "review", None, "soft vocals", "excerpt_not_found"),
        (
            b"<p>Low - Words</p><p>The album uses soft vocals.</p>",
            "album",
            None,
            "soft vocals",
            "recording_scope_unconfirmed",
        ),
        (
            b"<p>Low - Words</p><p>Low - Lullaby: soft vocals.</p>",
            "review",
            None,
            "soft vocals",
            "recording_scope_unconfirmed",
        ),
        (
            b"<p>Low - Words (Remix): soft vocals.</p>",
            "review",
            None,
            "soft vocals",
            "recording_scope_unconfirmed",
        ),
        (
            b"<title>Low - Words (Remix)</title><p>soft vocals</p>",
            "track",
            "Remix",
            "soft vocals",
            "matched",
        ),
        (
            b"<title>Low - Words</title><p>The remix has soft vocals.</p>",
            "track",
            None,
            "soft vocals",
            "recording_scope_unconfirmed",
        ),
        (b"<p>Low - Words: soft vocals.</p>", "review", None, "x" * 161, "excerpt_too_long"),
    ],
)
def test_sonic_excerpt_checks_text_and_recording_scope(
    html: bytes, target: str, version: str | None, excerpt: str, expected: str
) -> None:
    initial, final = "https://review.example/old", "https://review.example/new"
    source = DiscoverySource.model_validate(
        {
            "url": final,
            "source_type": "Review",
            "target_type": target,
            "claim": "Soft vocals",
            "sonic_excerpt": excerpt,
        }
    )
    track = DiscoveryTrack(artist="Low", title="Words", version_qualifier=version, sources=[source])
    report = sonic_excerpt_report([track], {initial: (final, parse_page(html))})
    (check,) = report["tracks"][0]["sources"]
    assert check["status"] == expected
    assert check["final_url"] == final
    assert report["verified_tracks"] == 1
    assert report["matched_tracks"] == int(expected == "matched")
    assert report["skips"] == ({} if expected == "matched" else {expected: 1})
