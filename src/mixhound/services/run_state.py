import asyncio
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from uuid import UUID

from mixhound.models.domain import (
    DiscoveryResearchResult,
    DiscoveryRun,
    DiscoveryTrack,
    RunMetrics,
)
from mixhound.models.investigation_research import Exploration, InvestigationResearch, ResearchStage
from mixhound.models.research import ResearchCandidate, ResearchOutput
from mixhound.models.state import RunProgress
from mixhound.services.deep_pool import DeepPool
from mixhound.services.errors import MixhoundError
from mixhound.services.evidence import Rejection
from mixhound.services.exclusions import NO_EXCLUSIONS, Exclusions, identity_keys
from mixhound.services.graph.model import Graph
from mixhound.services.graph.snapshot import GraphSnapshot
from mixhound.services.identity import WantedRecording
from mixhound.services.links import playable_link
from mixhound.services.pages import page_text_matches
from mixhound.services.ports import CatalogRecording
from mixhound.services.reading import PageText
from mixhound.services.run_trace import observe, observe_candidate, operation

CONCURRENCY = 4
# The page condenser's calls, many per run, add up under this one label.
CONDENSE_LABEL = "condense"
# LLM calls that support the research rather than research the references themselves.
RESEARCH_HELPER_LABELS = {"listening", "cover_quotes", CONDENSE_LABEL}
RESEARCH_STAGE = "research"
# Every stage in run order, for the progress step; a run skips the ones it does not need.
STAGE_ORDER = (
    "prepare",
    "context",
    RESEARCH_STAGE,
    "evidence",
    "catalog",
    "audio",
    "independent_verification",
    "link_search",
    "listening",
    "listening_verification",
    "publish",
)


async def bounded[T](
    items: Iterable[T],
    work: Callable[[T], Awaitable[None]],
    limit: int = CONCURRENCY,
) -> None:
    """Run `work` for every item with at most `limit` in flight; the first error propagates."""
    semaphore = asyncio.Semaphore(limit)

    async def one(item: T) -> None:
        async with semaphore:
            await work(item)

    tasks = [asyncio.ensure_future(one(item)) for item in items]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()


def alternates(track: DiscoveryTrack) -> tuple[str | None, str | None]:
    """Return a result's alternate artist and title."""
    return track.artist_alt, track.title_alt


class RunCancelledError(MixhoundError):
    """The active run was cancelled between stages."""


def _never() -> bool:
    return False


@dataclass
class LlmUsage:
    """Token, cost and tool counts of one agent run."""

    cost_usd: float | None = None
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    web_searches: int = 0
    turns: int = 0
    failed_fetches: int = 0
    tool_calls: dict[str, int] = field(default_factory=dict)
    tool_chars: dict[str, int] = field(default_factory=dict)

    def plus(self, other: LlmUsage) -> LlmUsage:
        """The usage of two calls together."""
        cost = (
            None
            if self.cost_usd is None and other.cost_usd is None
            else (self.cost_usd or 0) + (other.cost_usd or 0)
        )
        return LlmUsage(
            cost_usd=cost,
            input_tokens=self.input_tokens + other.input_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            web_searches=self.web_searches + other.web_searches,
            turns=self.turns + other.turns,
            failed_fetches=self.failed_fetches + other.failed_fetches,
            tool_calls=dict(Counter(self.tool_calls) + Counter(other.tool_calls)),
            tool_chars=dict(Counter(self.tool_chars) + Counter(other.tool_chars)),
        )


@dataclass
class RunState:
    """What one run accumulates while its results are verified."""

    run: DiscoveryRun
    cancelled: Callable[[], bool] = _never
    metrics: RunMetrics = field(default_factory=RunMetrics)
    confirmed: set[UUID] = field(default_factory=set)
    # URLs whose identity the server already established (catalog or page match).
    trusted_urls: dict[UUID, set[str]] = field(default_factory=dict)
    # Catalog answers per result, read again by the audio match and the agents.
    recordings: dict[UUID, CatalogRecording] = field(default_factory=dict)
    investigation_id: UUID | None = None
    investigation_graph: GraphSnapshot | None = None
    observed_graph: Graph | None = None
    prior_research: list[InvestigationResearch] = field(default_factory=list)
    exploration: Exploration = field(default_factory=Exploration)
    prior_exploration: list[Exploration] = field(default_factory=list)
    exploration_hits: dict[str, set[str]] = field(default_factory=dict)
    checkpoint: Callable[[], Awaitable[None]] | None = None
    deadline: float | None = None
    research_stages: dict[str, ResearchStage] = field(default_factory=dict)
    draft_notes: dict[str, list[ResearchCandidate]] = field(default_factory=dict)
    checked_research: set[str] = field(default_factory=set)
    catalog_down: bool = False
    # Earlier proposals of the session, which the tools refuse as candidates.
    exclusions: Exclusions = NO_EXCLUSIONS
    lead_upgrade_keys: set[str] = field(default_factory=set)
    # Catalog answers by recording key, so a recording checked twice costs one request.
    catalog_answers: dict[str, CatalogRecording | None] = field(default_factory=dict)
    # Recording lookups made by researchers for the catalog research quota.
    catalog_research_attempts: set[str] = field(default_factory=set)
    # Pages the agents opened: requested URL to final URL and page text; failures are not kept.
    pages: dict[str, tuple[str, PageText]] = field(default_factory=dict)
    # Artists of the candidate pool, whose paragraphs a shortened page keeps.
    focus_names: list[str] = field(default_factory=list)
    sparse: bool = False
    web_discoveries: int = 0
    ingest_graph_page: Callable[[str, str], None] | None = None
    ingest_graph_recording: Callable[[CatalogRecording], None] | None = None
    # Condensed page texts by URL and the shortened text they were condensed from.
    condensed: dict[tuple[str, str], str] = field(default_factory=dict)
    stage: str = "prepare"
    # What the run reports when it fails: the failure code or detail of the stage.
    detail: str = ""
    rejections: list[Rejection] = field(default_factory=list)
    # Each agent call's final answer (JSON or text) by label, for the diagnostic.
    answers: dict[str, str] = field(default_factory=dict)
    # Interim candidate notes of each failed agent call, by label, for the diagnostic.
    notes: dict[str, list[str]] = field(default_factory=dict)
    # Live searches and noted candidates of each running agent call, by label.
    counts: dict[str, tuple[int, int]] = field(default_factory=dict)
    completed_tool_calls: Counter[str] = field(default_factory=Counter)
    research_started: float | None = None
    # Each agent call's usage by label.
    usage: dict[str, LlmUsage] = field(default_factory=dict)
    reuse_counts: Counter[str] = field(default_factory=Counter)
    # The failure code that cut the research off and where the results stand in from instead;
    # None for a research that answered. The first cut-off wins.
    stopped: tuple[str, str] | None = None
    # The candidate pool, which a research cut off before any note falls back to.
    pool: list[dict[str, object]] = field(default_factory=list)
    deep_pool: DeepPool | None = None
    # The results under verification, which a later failure still keeps as unverified leads.
    salvage: DiscoveryResearchResult | None = None

    def stop_early(self, code: str, source: str) -> None:
        """Mark the run partial: `code` cut its research off and `source` stands in for it."""
        observe("research.cutoff", code=code, source=source)
        self.run.partial = True
        self.detail = code
        if self.stopped is None:
            self.stopped = (code, source)

    def history_rejection(self, track: DiscoveryTrack, stage: str) -> str | None:
        """Admit one previously shown lead supported by a newly observed track page."""
        keys = identity_keys(track)
        if self.exclusions.blocks(keys):
            reason = "Previously proposed recording"
        elif not self.exclusions.is_upgrade(track) or keys & self.lead_upgrade_keys:
            return None
        elif self.lead_upgrade_keys:
            reason = "Previously shown lead: upgrade slot used"
        else:
            known = {url for key in keys for url in self.exclusions.prior_urls.get(key, ())}
            wanted = WantedRecording(
                track.artist, track.title, track.version_qualifier, alternates(track)
            )
            for source in track.sources:
                entry = self.pages.get(source.url)
                if source.target_type != "track" or entry is None:
                    continue
                url, page = entry
                if (
                    source.url not in known
                    and url not in known
                    and page_text_matches(page.text(), wanted, exact_version=True)
                ):
                    self.lead_upgrade_keys.update(keys)
                    return None
            reason = "Previously shown lead: no new matching track page"
        observe_candidate("candidate.history", track, stage=stage, reason=reason)
        return reason

    def check(self) -> None:
        """Stop the run between steps once it was cancelled."""
        if self.cancelled():
            raise RunCancelledError

    def trust(self, track: DiscoveryTrack, url: str) -> None:
        """Mark a result confirmed and a URL as establishing its identity."""
        observe("candidate.confirmed", candidate=track.id, url=url)
        self.confirmed.add(track.id)
        self.trusted_urls.setdefault(track.id, set()).add(url)

    @contextmanager
    def enter(self, name: str) -> Iterator[None]:
        """Name the current stage and add its wall time to the run metrics."""
        self.check()
        self.stage = name
        started = time.monotonic()
        if name == RESEARCH_STAGE and self.research_started is None:
            self.research_started = started
        try:
            with operation("stage", name=name):
                yield
        finally:
            stages = self.metrics.stages
            stages[name] = round(stages.get(name, 0.0) + time.monotonic() - started, 2)

    def listener(self, label: str) -> Callable[[int, int], None]:
        """Record one agent call's live searches and noted candidates under `label`."""

        def hear(searches: int, candidates: int) -> None:
            self.counts[label] = (searches, candidates)

        return hear

    def progress(self, timeout: float) -> RunProgress:
        """Return the progress reported to the client."""
        elapsed = (
            time.monotonic() - self.research_started if self.research_started is not None else 0.0
        )
        step = STAGE_ORDER.index(self.stage) + 1 if self.stage in STAGE_ORDER else 0
        verified, with_listening_links = self._verification_counts()
        return RunProgress(
            stage=self.stage,
            step=step,
            steps=len(STAGE_ORDER),
            elapsed=round(elapsed, 1),
            timeout=timeout,
            searches=sum(count[0] for count in self.counts.values()),
            candidates=sum(count[1] for count in self.counts.values()),
            tool_calls=dict(self.completed_tool_calls),
            verified=verified,
            with_listening_links=with_listening_links,
        )

    def _verification_counts(self) -> tuple[int | None, int | None]:
        if self.salvage is None:
            return None, None
        tracks = {track.id: track for track in self.salvage.results + self.salvage.unverified_leads}
        return (
            len(self.confirmed.intersection(tracks)),
            sum(
                any(
                    link.reachable is True and playable_link(link) for link in track.listening_links
                )
                for track in tracks.values()
            ),
        )

    def add_usage(self, label: str, usage: LlmUsage) -> None:
        """Add one agent call's usage to the run metrics; calls under one label add up."""
        known = self.usage.get(label)
        self.usage[label] = known.plus(usage) if known is not None else usage
        metrics = self.metrics
        metrics.llm_calls += 1
        if usage.cost_usd is not None:
            metrics.cost_usd = round((metrics.cost_usd or 0) + usage.cost_usd, 4)
        metrics.input_tokens += usage.input_tokens
        metrics.cached_input_tokens += usage.cached_input_tokens
        metrics.output_tokens += usage.output_tokens
        metrics.web_searches += usage.web_searches
        if label not in RESEARCH_HELPER_LABELS:
            metrics.research_searches += usage.web_searches
        metrics.turns += usage.turns
        metrics.failed_fetches += usage.failed_fetches
        for tool, count in usage.tool_calls.items():
            metrics.tool_calls[tool] = metrics.tool_calls.get(tool, 0) + count
        for tool, chars in usage.tool_chars.items():
            metrics.tool_chars[tool] = metrics.tool_chars.get(tool, 0) + chars

    def visit_page(self, route: str | None, url: str, final: str) -> None:
        """Record the requested and resolved address of an opened exploration page."""
        if route is not None:
            self.exploration.pages.update((url, final))

    def reused(self, kind: str) -> None:
        """Count reused work without attributing model usage to this run."""
        observe("cache.hit", namespace=kind)
        self.metrics.cache_hits += 1
        self.reuse_counts[kind] += 1

    def record_stage(self, name: str, output: ResearchOutput, *, complete: bool) -> None:
        """Keep a stage result for future investigation runs."""
        observe("research.output", name=name, complete=complete, output=output)
        if self.investigation_id is not None:
            self.research_stages[name] = ResearchStage(
                name=name, complete=complete, output=output.model_copy(deep=True)
            )
