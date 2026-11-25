import os
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from importlib.metadata import version

import httpx
import structlog
from pydantic import SecretStr

from mixhound.agents.condenser import PageCondenser
from mixhound.agents.runner import PydanticResearchAgents
from mixhound.config import ObservabilitySettings, SearchSettings, Settings
from mixhound.infrastructure.cache import DiskCache, MemoryCache
from mixhound.infrastructure.cached_pages import CachedPages
from mixhound.infrastructure.catalogs.deadwax import DEFAULT_SOURCES, open_catalog
from mixhound.infrastructure.ffmpeg import FfmpegDecoder
from mixhound.infrastructure.http import FetchPolicy, PageFetcher, open_http_client
from mixhound.infrastructure.langfuse import LangfuseTrace
from mixhound.infrastructure.llm.factory import ModelFactory
from mixhound.infrastructure.logs import setup_logging
from mixhound.infrastructure.queue import AsyncioRunQueue
from mixhound.infrastructure.search.brave import BraveSearch
from mixhound.infrastructure.search.cached import CachedSearch
from mixhound.infrastructure.search.fallback import FallbackSearch
from mixhound.infrastructure.search.searxng import Pacer, SearxngSearch
from mixhound.infrastructure.skills import load_catalog
from mixhound.infrastructure.storage.files import (
    FileDiagnostics,
    FileResearchContextGraphs,
    FileResearchContexts,
    FileResearchRecords,
    FileRuns,
    FileSessions,
    FileStore,
)
from mixhound.infrastructure.storage.memory import (
    MemoryDiagnostics,
    MemoryResearchContextGraphs,
    MemoryResearchContexts,
    MemoryResearchRecords,
    MemoryRuns,
    MemorySessions,
)
from mixhound.infrastructure.storage.owner import claim_owner
from mixhound.infrastructure.storage.trace import TraceArchive, database_path
from mixhound.infrastructure.storage.trace_reader import TraceReader
from mixhound.infrastructure.trace_export import TraceExporter
from mixhound.memory.repository import (
    DiagnosticsRepository,
    ResearchContextGraphRepository,
    ResearchContextRepository,
    ResearchRecordRepository,
    RunRepository,
    SessionRepository,
)
from mixhound.models.responses import ProvidersOut
from mixhound.services.audio import AudioAnalyzer, AudioMatcher
from mixhound.services.discovery import DiscoveryExecutor
from mixhound.services.graph.snapshot import GraphSnapshot
from mixhound.services.pages import PageInspector
from mixhound.services.ports import (
    AudioDecoder,
    Cache,
    PageFetch,
    RunQueue,
    TrackCatalog,
    WebSearch,
)
from mixhound.services.research import ResearchSteps
from mixhound.services.research_contexts import ResearchContextGraphs, ResearchContextService
from mixhound.services.run_events import RunEvents
from mixhound.services.run_trace import TraceEvent
from mixhound.services.runs import RunService
from mixhound.services.seed import Seeder
from mixhound.services.sessions import SessionService
from mixhound.services.skills import CONDENSE_SKILL, SkillCatalog
from mixhound.services.verification import ResultVerifier
from mixhound.tools.deps import Toolbox


@dataclass(frozen=True)
class Repositories:
    """Where sessions, runs and diagnostics are stored."""

    sessions: SessionRepository
    runs: RunRepository
    diagnostics: DiagnosticsRepository
    research_contexts: ResearchContextRepository
    graphs: ResearchContextGraphRepository[GraphSnapshot]
    research: ResearchRecordRepository


@dataclass(frozen=True)
class Container:
    """Resources owned by one application process."""

    settings: Settings
    skills: SkillCatalog
    repositories: Repositories
    catalog: TrackCatalog
    pages: PageFetch
    cache: Cache
    decoder: AudioDecoder
    search: WebSearch | None
    queue: RunQueue
    models: ModelFactory
    discovery: DiscoveryExecutor
    sessions: SessionService
    research_contexts: ResearchContextService
    runs: RunService
    providers: ProvidersOut


def open_repositories(settings: Settings) -> Repositories:
    """Create the repositories of the configured storage backend."""
    if settings.storage.backend == "memory":
        return Repositories(
            MemorySessions(),
            MemoryRuns(),
            MemoryDiagnostics(),
            MemoryResearchContexts(),
            MemoryResearchContextGraphs(),
            MemoryResearchRecords(),
        )
    store = FileStore(settings.data_dir / "store")
    return Repositories(
        FileSessions(store),
        FileRuns(store),
        FileDiagnostics(store),
        FileResearchContexts(store),
        FileResearchContextGraphs(store),
        FileResearchRecords(store),
    )


def providers_status(settings: Settings, *, search: WebSearch | None, audio: bool) -> ProvidersOut:
    """What the process is configured to use, without revealing any key."""
    deadwax = settings.deadwax
    return ProvidersOut(
        model=settings.llm.model,
        helper_model=settings.llm.helper_model,
        fallback_model=settings.llm.fallback_model,
        web_search=search is not None,
        audio=audio,
        catalog_keys={
            "lastfm": deadwax.lastfm_api_key is not None,
            "discogs": deadwax.discogs_token is not None,
            "youtube": deadwax.youtube_api_key is not None,
            "spotify": deadwax.spotify_client_id is not None
            and deadwax.spotify_client_secret is not None,
        },
    )


async def _prune(cache: Cache) -> None:
    """Drop expired entries of a disk cache; a failure only leaves them for next time."""
    if isinstance(cache, DiskCache):
        try:
            await cache.prune()
        except OSError:
            structlog.get_logger("mixhound").exception("cache_prune_failed")


async def _open_search(
    settings: SearchSettings, cache: Cache, stack: AsyncExitStack
) -> WebSearch | None:
    """Brave, SearXNG, or Brave falling back to SearXNG, cached; None without either."""
    if settings.brave_api_key is None and settings.searxng_url is None:
        return None
    client = await stack.enter_async_context(httpx.AsyncClient(timeout=settings.timeout))
    engines: list[WebSearch] = []
    if settings.brave_api_key is not None:
        key = settings.brave_api_key.get_secret_value()
        engines.append(BraveSearch(client, key, results=settings.results))
    if settings.searxng_url is not None:
        engines.append(
            SearxngSearch(
                client,
                str(settings.searxng_url),
                results=settings.results,
                pacer=Pacer(settings.searxng_min_interval),
            )
        )
    search = engines[0] if len(engines) == 1 else FallbackSearch(engines[0], engines[1])
    return CachedSearch(search, cache, private=True)


def _trace_secrets(settings: Settings) -> tuple[str, ...]:
    secrets = tuple(
        value.get_secret_value()
        for group in (settings.llm, settings.deadwax, settings.search, settings.observability)
        for value in vars(group).values()
        if isinstance(value, SecretStr)
    )
    secrets += tuple(
        value
        for key, value in os.environ.items()
        if key
        in {
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
            "CLAUDE_CODE_OAUTH_TOKEN",
        }
    )
    return secrets


async def _open_trace_export(
    settings: ObservabilitySettings, stack: AsyncExitStack
) -> Callable[[TraceEvent], None]:
    observers: list[Callable[[TraceEvent], None]] = []
    if settings.otlp_endpoint:
        client = await stack.enter_async_context(httpx.AsyncClient())
        exporter = TraceExporter(settings.otlp_endpoint, client)
        await stack.enter_async_context(exporter.open())
        observers.append(exporter.observe)
    url, public_key, secret_key = (
        settings.langfuse_url,
        settings.langfuse_public_key,
        settings.langfuse_secret_key,
    )
    if url is not None and public_key is not None and secret_key is not None:
        client = await stack.enter_async_context(
            httpx.AsyncClient(
                auth=httpx.BasicAuth(public_key.get_secret_value(), secret_key.get_secret_value()),
                headers={"x-langfuse-ingestion-version": "4"},
                trust_env=False,
            )
        )
        endpoint = f"{str(url).rstrip('/')}/api/public/otel/v1/traces"
        exporter = TraceExporter(endpoint, client, batch_size=32)
        await stack.enter_async_context(exporter.open())
        observers.append(LangfuseTrace(exporter).observe)

    def export(event: TraceEvent) -> None:
        for observe in observers:
            observe(event)

    return export


@asynccontextmanager
async def open_container(settings: Settings) -> AsyncIterator[Container]:
    """Create application resources and release them on exit."""
    secrets = _trace_secrets(settings)
    setup_logging(settings.log, secrets=secrets)
    log = structlog.get_logger("mixhound")
    async with AsyncExitStack() as stack:
        skills = load_catalog(settings.skills_dir)
        client = await stack.enter_async_context(open_http_client(settings.http))
        cache: Cache = (
            DiskCache(settings.data_dir / "cache", enabled=settings.cache.enabled)
            if settings.storage.backend == "files"
            else MemoryCache()
        )
        catalog = await stack.enter_async_context(
            open_catalog(settings.deadwax, settings.data_dir, cache)
        )
        search = await _open_search(settings.search, cache, stack)
        owner = settings.storage.backend == "memory" or stack.enter_context(
            claim_owner(settings.data_dir / "store" / "owner.lock")
        )
        queue = AsyncioRunQueue(max_pending=settings.queue.max_pending)
        models = ModelFactory(settings.llm, os.environ)
        stack.push_async_callback(models.aclose)
        pages = CachedPages(PageFetcher(client, FetchPolicy.from_settings(settings.http)), cache)
        decoder = FfmpegDecoder()
        verifier = ResultVerifier(catalog, PageInspector(pages), cache)
        audio = AudioAnalyzer(pages, decoder, cache) if decoder.available() else None
        condenser = (
            PageCondenser(
                models,
                skills.get(CONDENSE_SKILL).instructions(),
                settings.reading.condense_threshold,
                cache=cache,
            )
            if settings.reading.condense
            else None
        )
        agents = PydanticResearchAgents(models, Toolbox(pages, catalog, search, condenser, cache))
        repositories = open_repositories(settings)
        research_contexts = ResearchContextService(repositories.research_contexts)
        catalog_sources = settings.deadwax.sources
        discovery = DiscoveryExecutor(
            Seeder(
                catalog,
                audio,
                catalog,
                DEFAULT_SOURCES if catalog_sources is None else tuple(catalog_sources),
            ),
            verifier,
            AudioMatcher(audio),
            ResearchSteps(agents, verifier, skills),
            scoring=settings.scoring,
        )
        telemetry = settings.observability
        archive = None
        if owner and telemetry.enabled and settings.storage.backend == "files":
            export = await _open_trace_export(telemetry, stack)
            archive = await stack.enter_async_context(
                TraceArchive(
                    database_path(settings.data_dir), secrets, telemetry.retention_days, export
                ).open()
            )
        runs = RunService(
            repositories.sessions,
            repositories.runs,
            repositories.diagnostics,
            queue,
            discovery,
            events=RunEvents(),
            research_contexts=research_contexts,
            graphs=ResearchContextGraphs(repositories.graphs),
            research=repositories.research,
            owner=owner,
            trace_factory=archive.new if archive is not None else None,
            debug_reader=TraceReader(settings.data_dir).debug_candidates,
            release=telemetry.release or version("mixhound"),
            default_model=settings.llm.model,
        )
        stack.push_async_callback(runs.shutdown)
        if owner:
            await _prune(cache)
            await runs.reconcile()
        container = Container(
            settings=settings,
            skills=skills,
            repositories=repositories,
            catalog=catalog,
            pages=pages,
            cache=cache,
            decoder=decoder,
            search=search,
            queue=queue,
            models=models,
            discovery=discovery,
            sessions=SessionService(
                repositories.sessions, repositories.runs, PageInspector(pages), research_contexts
            ),
            research_contexts=research_contexts,
            runs=runs,
            providers=providers_status(settings, search=search, audio=audio is not None),
        )
        log.info(
            "application_started",
            skills=len(skills.skills),
            web_search=search is not None,
            owner=owner,
        )
        try:
            yield container
        finally:
            log.info("application_stopped")
