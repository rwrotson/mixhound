from collections.abc import Awaitable, Callable
from pathlib import Path
from uuid import uuid4

import pytest

from mixhound.infrastructure.cache import DiskCache, MemoryCache
from mixhound.services.cache import CacheCodec, CacheSpace, cached_value, remember, run_reuse

SPACE = CacheSpace("ns", 10)


async def test_remember_keeps_definitive_answers() -> None:
    cache = MemoryCache()
    calls: list[object] = []

    def compute(value: object) -> Callable[[], Awaitable[object]]:
        async def inner() -> object:
            calls.append(value)
            return value

        return inner

    assert await remember(cache, SPACE, "a", compute({"v": 1})) == {"v": 1}
    assert await remember(cache, SPACE, "a", compute({"v": 2})) == {"v": 1}
    assert await remember(cache, SPACE, "unknown", compute(None)) is None
    assert await remember(cache, SPACE, "unknown", compute(None)) is None
    assert calls == [{"v": 1}, None, None]


async def test_a_codec_encodes_and_a_failed_decode_recomputes() -> None:
    cache = MemoryCache()
    codec = CacheCodec[tuple[int, int]](encode=list, decode=lambda raw: (raw[0], raw[1]))  # type: ignore[index]

    async def pair() -> tuple[int, int]:
        return (1, 2)

    assert await remember(cache, SPACE, "p", pair, codec) == (1, 2)
    assert await cached_value(cache, SPACE, "p") == [1, 2]
    assert await remember(cache, SPACE, "p", pair, codec) == (1, 2)
    await cache.set(SPACE.storage_namespace, "p", None, 10)
    assert await remember(cache, SPACE, "p", pair, codec) == (1, 2)


async def test_private_cache_requires_a_project_and_corrupt_results_are_recomputed() -> None:
    now = 0.0
    cache = MemoryCache(clock=lambda: now)
    space = CacheSpace("private", None, private=True)
    scope = uuid4()
    hits: list[str] = []

    def decode(value: object) -> str:
        if isinstance(value, dict):
            return str(value["answer"])
        raise ValueError("Expected an object")

    codec = CacheCodec[str](encode=lambda value: {"answer": value}, decode=decode)

    async def computed() -> str:
        return "fresh"

    assert await cached_value(cache, space, "key") is None
    assert await remember(cache, space, "key", computed) == "fresh"
    with run_reuse(None, refresh=False, hit=hits.append):
        assert await remember(cache, space, "key", computed) == "fresh"
    assert not cache.entries

    await cache.set("investigation-private", f"{scope}:key", {}, None)
    with run_reuse(scope, refresh=False, hit=hits.append):
        assert await remember(cache, space, "key", computed, codec) == "fresh"
        assert await cached_value(cache, space, "key") == {"answer": "fresh"}
    assert not hits

    now = 100.0
    assert await cache.get("investigation-private", f"{scope}:key") == (True, {"answer": "fresh"})
    with run_reuse(scope, refresh=False, hit=hits.append):
        assert await remember(cache, space, "key", computed, codec) == "fresh"
    with run_reuse(uuid4(), refresh=False, hit=hits.append):
        assert await cached_value(cache, space, "key") is None
    assert hits == ["investigation-private"]


@pytest.mark.parametrize("private", [False, True])
async def test_finite_ttl_expires_between_runs_but_preserves_run_reuse(*, private: bool) -> None:
    now = 0.0
    cache = MemoryCache(clock=lambda: now)
    space = CacheSpace("ns", 10, private=private)
    scope = uuid4()
    hits: list[str] = []

    async def compute() -> float:
        return now

    with run_reuse(scope, refresh=False, hit=hits.append):
        assert await remember(cache, space, "key", compute) == 0.0

    now = 5.0
    with run_reuse(scope, refresh=False, hit=hits.append):
        assert await cached_value(cache, space, "key") == 0.0
        assert await remember(cache, space, "key", compute) == 0.0
        now = 11.0
        assert await cached_value(cache, space, "key") == 0.0
        assert await remember(cache, space, "key", compute) == 0.0

    with run_reuse(scope, refresh=False, hit=hits.append):
        assert await cached_value(cache, space, "key") is None
        assert await remember(cache, space, "key", compute) == 11.0

    assert hits == ["investigation-ns" if private else "ns"] * 2


async def test_refresh_replaces_the_persisted_value_and_restarts_its_ttl() -> None:
    now = 0.0
    cache = MemoryCache(clock=lambda: now)
    hits: list[str] = []

    async def compute() -> float:
        return now

    assert await remember(cache, SPACE, "key", compute) == 0.0
    now = 5.0
    with run_reuse(None, refresh=True, hit=hits.append):
        assert await remember(cache, SPACE, "key", compute) == 5.0
        now = 6.0
        assert await cached_value(cache, SPACE, "key") == 5.0
        assert await remember(cache, SPACE, "key", compute) == 5.0

    now = 11.0
    with run_reuse(None, refresh=False, hit=hits.append):
        assert await remember(cache, SPACE, "key", compute) == 5.0
    now = 16.0
    with run_reuse(None, refresh=False, hit=hits.append):
        assert await remember(cache, SPACE, "key", compute) == 16.0
    assert hits == ["ns", "ns"]


async def test_finite_ttl_ignores_old_indefinite_disk_entries(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path, clock=lambda: 0.0)
    await cache.set("ns", "key", "old", None)
    hits: list[str] = []

    async def compute() -> str:
        return "fresh"

    assert await cached_value(cache, SPACE, "key") is None
    with run_reuse(None, refresh=False, hit=hits.append):
        assert await cached_value(cache, SPACE, "key") is None
        assert await remember(cache, SPACE, "key", compute) == "fresh"
    assert not hits
    assert await cached_value(cache, SPACE, "key") == "fresh"
