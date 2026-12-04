import asyncio
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
from pydantic import HttpUrl, SecretStr

from mixhound.config import CacheSettings, SearchSettings, Settings, StorageSettings
from mixhound.container import open_container
from mixhound.infrastructure.cache import DiskCache, MemoryCache
from mixhound.infrastructure.search.brave import BraveSearch
from mixhound.infrastructure.search.cached import CachedSearch
from mixhound.infrastructure.search.fallback import FallbackSearch
from mixhound.infrastructure.search.searxng import SearxngSearch
from mixhound.infrastructure.storage.files import FileRuns
from mixhound.infrastructure.storage.memory import MemoryRuns
from mixhound.models.domain import (
    DiscoveryReference,
    DiscoveryRun,
    DiscoveryRunInput,
    DiscoverySession,
    DiscoverySettings,
)
from mixhound.services.skills import RESEARCH_SKILL
from tests.support.runs import FakeExecutor


async def test_container_opens_file_storage_and_skills(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, cache=CacheSettings(enabled=False))

    async with open_container(settings) as container:
        assert RESEARCH_SKILL in container.skills.skills
        assert isinstance(container.repositories.runs, FileRuns)
        assert isinstance(container.cache, DiskCache)
        assert not container.cache.enabled
        assert container.search is None


async def test_discovery_exports_to_langfuse_and_metadata_collector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[httpx.Request] = []
    langfuse_started = asyncio.Event()
    collector_started = asyncio.Event()
    release_langfuse = asyncio.Event()

    async def send(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if request.url.host == "127.0.0.1":
            langfuse_started.set()
            await release_langfuse.wait()
        else:
            collector_started.set()
        return httpx.Response(200)

    def client(
        *,
        auth: httpx.Auth | None = None,
        headers: dict[str, str] | None = None,
        trust_env: bool = True,
    ) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            auth=auth, headers=headers, trust_env=trust_env, transport=httpx.MockTransport(send)
        )

    monkeypatch.setattr(
        "mixhound.container.httpx", SimpleNamespace(AsyncClient=client, BasicAuth=httpx.BasicAuth)
    )
    for key, value in {
        "LANGFUSE_URL": "http://127.0.0.1:3000",
        "LANGFUSE_PUBLIC_KEY": "pk-test",
        "LANGFUSE_SECRET_KEY": "sk-test",
        "OTLP_ENDPOINT": "http://collector/v1/traces",
        "RELEASE": "test-rev",
    }.items():
        monkeypatch.setenv(f"MIXHOUND_OBSERVABILITY__{key}", value)

    async with open_container(Settings(data_dir=tmp_path)) as container:
        reference = DiscoveryReference(kind="manual", artist="Seed", title="Song")
        session = DiscoverySession(name="Test", references=[reference])
        await container.repositories.sessions.save(session)
        monkeypatch.setattr(container.discovery, "execute", FakeExecutor().execute)
        run = await container.runs.create(
            session.id, "private prompt sk-test", [reference], DiscoverySettings()
        )
        try:
            async with asyncio.timeout(5):
                updates = [update async for update in await container.runs.follow(run.id)]
                assert updates
                assert (await container.runs.get(run.id)).status == "completed"
                await langfuse_started.wait()
                await collector_started.wait()
        finally:
            release_langfuse.set()

    assert {str(request.url) for request in sent} == {
        "http://127.0.0.1:3000/api/public/otel/v1/traces",
        "http://collector/v1/traces",
    }
    local = b""
    for request in sent:
        assert request.headers["content-type"] == "application/json"
        if request.url.host == "127.0.0.1":
            expected = httpx.BasicAuth("pk-test", "sk-test")
            authorized = next(expected.auth_flow(httpx.Request("POST", request.url)))
            assert request.headers["authorization"] == authorized.headers["authorization"]
            assert request.headers["x-langfuse-ingestion-version"] == "4"
            local += request.content
        else:
            assert "authorization" not in request.headers
            assert "x-langfuse-ingestion-version" not in request.headers
            assert b"private prompt" not in request.content
    assert str(run.id).encode() in local
    assert b"langfuse.trace.metadata.mixhound_run_id" in local
    assert b"langfuse.observation.input" in local
    assert b"private prompt [redacted]" in local
    assert b"sk-test" not in local


async def test_container_can_keep_everything_in_memory_and_search(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path,
        storage=StorageSettings(backend="memory"),
        search=SearchSettings(brave_api_key=SecretStr("key")),
    )

    async with open_container(settings) as container:
        assert isinstance(container.repositories.runs, MemoryRuns)
        assert isinstance(container.cache, MemoryCache)
        assert isinstance(container.search, CachedSearch)
        assert isinstance(container.search.inner, BraveSearch)


@pytest.mark.parametrize(
    ("search", "engine"),
    [
        (SearchSettings(searxng_url=HttpUrl("http://localhost:8888")), SearxngSearch),
        (
            SearchSettings(
                brave_api_key=SecretStr("key"), searxng_url=HttpUrl("http://localhost:8888")
            ),
            FallbackSearch,
        ),
    ],
)
async def test_container_searches_through_searxng(
    tmp_path: Path, search: SearchSettings, engine: type
) -> None:
    settings = Settings(data_dir=tmp_path, storage=StorageSettings(backend="memory"), search=search)

    async with open_container(settings) as container:
        assert isinstance(container.search, CachedSearch)
        assert isinstance(container.search.inner, engine)
        assert container.providers.web_search


async def test_container_reconciles_runs_a_previous_process_left(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, cache=CacheSettings(enabled=False))
    async with open_container(settings) as container:
        session = DiscoverySession(name="Test")
        await container.repositories.sessions.save(session)
        left = DiscoveryRun(session_id=session.id, input=DiscoveryRunInput(), status="running")
        await container.repositories.runs.save(left)

    async with open_container(settings) as container:
        run = await container.runs.get(left.id)
        assert container.runs.ready
        assert container.providers.model == settings.llm.model
        assert container.providers.catalog_keys == {
            "lastfm": False,
            "discogs": False,
            "youtube": False,
            "spotify": False,
        }
        assert await container.sessions.list_all() == [session]

    assert (run.status, run.failure_code) == ("failed", "interrupted")


async def test_container_reconciles_queued_run_beside_malformed_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    settings = Settings(data_dir=tmp_path, cache=CacheSettings(enabled=False))
    async with open_container(settings) as container:
        session = DiscoverySession(name="Test")
        await container.repositories.sessions.save(session)
        queued = DiscoveryRun(session_id=session.id, input=DiscoveryRunInput())
        await container.repositories.runs.save(queued)

    malformed = tmp_path / "store" / "runs" / f"{UUID(int=0)}.json"
    malformed.write_bytes(b"{")

    async with open_container(settings) as container:
        run = await container.runs.get(queued.id)

    assert (run.status, run.failure_code) == ("failed", "interrupted")
    assert malformed.read_bytes() == b"{"
    assert str(malformed) in caplog.text


async def test_second_process_does_not_own_the_runs(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, cache=CacheSettings(enabled=False))
    async with open_container(settings) as first, open_container(settings) as second:
        assert first.runs.ready
        assert not second.runs.ready


async def test_failed_cache_prune_does_not_stop_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(self: DiskCache) -> None:
        raise OSError("disk gone")

    monkeypatch.setattr(DiskCache, "prune", broken)

    async with open_container(Settings(data_dir=tmp_path)) as container:
        assert container.runs.ready
