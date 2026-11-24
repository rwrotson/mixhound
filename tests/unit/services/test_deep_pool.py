from mixhound.models.research import ResearchPath
from mixhound.services.deep_pool import MAX_STEPS, POOL_LIMIT, DeepPool
from mixhound.services.reading import PageText
from tests.support.factories import candidate


def test_pool_limits_unique_recordings_and_retains_versioned_provenance() -> None:
    pool = DeepPool()
    url = "https://radio.example/episode"
    final_url = "https://radio.example/archive/episode"
    pages = {url: (final_url, PageText((), "Band — Song (Live)"))}
    live = candidate(
        artist="Band",
        title="Song (Live)",
        closest_reference_ids=["id", "invalid"],
        discovery_paths=[ResearchPath(strategy="web", explanation="Radio", source_url=url)],
    )
    assert pool.candidate("free_web", live, pages, {"id"}) is not None
    studio = {"artist": "Band", "title": "Song", "reference_id": "id", "url": url}
    pool.catalog(studio, "credits")
    pool.catalog({"artist": "Artist only"}, "credits")
    assert len(pool.recordings) == 2
    for index in range(POOL_LIMIT):
        pool.catalog({"artist": "Band", "title": f"Track {index}"}, "credits")
    assert len(pool.recordings) == POOL_LIMIT
    assert pool.candidate("credits", candidate(artist="Overflow", title="Song"), {}, set()) is None
    assert pool.candidate("free_web", live, pages, {"id"}) is not None
    origin = next(iter(next(iter(pool.recordings.values())).origins))
    assert (origin.references, origin.url, origin.excerpt) == (
        ("id",),
        final_url,
        "Band — Song (Live)",
    )


def test_pool_bounds_next_steps_per_route() -> None:
    pool = DeepPool()
    url = "https://radio.example/episode"
    assert not pool.next_step("free_web", url, " ")
    for index in range(MAX_STEPS):
        assert pool.next_step("free_web", url, f"Follow artist {index}")
    assert not pool.next_step("free_web", url, "Follow artist 0")
    assert not pool.next_step("free_web", url, "Follow another artist")
    assert pool.next_step("credits", url, "Follow another artist")
