from uuid import uuid4

import pytest

from mixhound.infrastructure.cache import MemoryCache
from mixhound.infrastructure.cached_pages import CachedPages
from mixhound.services.cache import run_reuse
from mixhound.services.ports import AUDIO, FetchError
from mixhound.services.reading import read_page
from tests.fakes import FakeFetch

URL = "https://reviews.example/song"


async def test_public_pages_and_parsing_are_shared_until_explicit_refresh() -> None:
    fetch = FakeFetch({"reviews.example/song": b"<title>Old</title><p>Song</p>"})
    cache = MemoryCache()
    pages = CachedPages(fetch, cache)
    hits: list[str] = []

    with run_reuse(uuid4(), refresh=False, hit=hits.append):
        _, first = await read_page(pages, URL, cache)
    assert first.header == ("Title: Old",)
    fetch.replies["reviews.example/song"] = b"<title>New</title><p>Song</p>"
    with run_reuse(uuid4(), refresh=False, hit=hits.append):
        assert await read_page(pages, URL, cache) == (URL, first)
    assert hits == ["web-page-v2", "parsed-page-v1"]
    assert len(fetch.requests) == 1

    with run_reuse(uuid4(), refresh=True, hit=hits.append):
        _, latest = await read_page(pages, URL, cache)
        assert await read_page(pages, URL, cache) == (URL, latest)
    assert latest.header == ("Title: New",)
    assert len(fetch.requests) == 2


async def test_private_urls_and_json_do_not_cross_investigations() -> None:
    private = f"{URL}?token=example"
    fetch = FakeFetch({"reviews.example/song": {"value": "old"}})
    pages = CachedPages(fetch, MemoryCache())
    project = uuid4()
    with run_reuse(project, refresh=False, hit=lambda _: None):
        assert await pages.json(private) == {"value": "old"}
    fetch.replies["reviews.example/song"] = {"value": "new"}
    with run_reuse(project, refresh=False, hit=lambda _: None):
        assert await pages.json(private) == {"value": "old"}
    with run_reuse(uuid4(), refresh=False, hit=lambda _: None):
        assert await pages.json(private) == {"value": "new"}
        assert await pages.json(private, headers={"If-None-Match": "tag"}) == {"value": "new"}
    assert len(fetch.requests) == 3


async def test_transient_page_failures_preserve_previous_observations_and_gone_replaces_them() -> (
    None
):
    fetch = FakeFetch({"reviews.example/song": b"Old"})
    pages = CachedPages(fetch, MemoryCache())
    project = uuid4()
    with run_reuse(project, refresh=False, hit=lambda _: None):
        assert await pages.page(URL) == (URL, b"Old")
    fetch.replies["reviews.example/song"] = FetchError("busy", 503)
    with (
        run_reuse(project, refresh=True, hit=lambda _: None),
        pytest.raises(FetchError, match="busy"),
    ):
        await pages.page(URL)
    with run_reuse(project, refresh=False, hit=lambda _: None):
        assert await pages.page(URL) == (URL, b"Old")
    fetch.replies["reviews.example/song"] = FetchError("gone", 410)
    for refresh in (True, False):
        with (
            run_reuse(project, refresh=refresh, hit=lambda _: None),
            pytest.raises(FetchError, match="gone"),
        ):
            await pages.page(URL)
    fetch.replies["reviews.example/song"] = b"Fresh bytes"
    assert await pages.page(URL, accept=AUDIO) == (URL, b"Fresh bytes")
    assert len(fetch.requests) == 4
