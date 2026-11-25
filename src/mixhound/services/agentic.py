import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from uuid import UUID

from mixhound.memory.context import RunHistory
from mixhound.models.domain import DiscoveryReference, DiscoveryTrack, SonicProfile
from mixhound.models.research import ResearchCandidate, ResearchOutput
from mixhound.services.audio import AudioMatcher
from mixhound.services.budgets import DEPTH_BUDGETS
from mixhound.services.context import StrategyShare, build_context
from mixhound.services.deep_pool import POOL_LIMIT
from mixhound.services.evidence import candidate_key, has_sonic_evidence, research_result
from mixhound.services.evidence.covers import catalog_cover_url, needs_cover_evidence
from mixhound.services.exclusions import Exclusions, metadata_key
from mixhound.services.graph.browse import neighbors
from mixhound.services.graph.expand import DeepExpansion, Expansion
from mixhound.services.graph.feedback import apply_feedback
from mixhound.services.graph.rank import rank
from mixhound.services.graph.traits import aggregate_traits, page_traits
from mixhound.services.identity import canonical_name, normalize, recording_key
from mixhound.services.ports import CatalogLead, CatalogProfile, CatalogRecording, CatalogSource
from mixhound.services.preparation import Preparation, ReferenceFacts, lead_artists
from mixhound.services.research import DelegateLimits, ResearchError, ResearchSteps
from mixhound.services.research_reuse import prior_candidates, reference_keys, reference_yield
from mixhound.services.run_state import RunState
from mixhound.services.run_trace import observe
from mixhound.services.seed import (
    MAX_SEED_REFERENCES,
    LeadPool,
    Seeder,
    reference_leads,
    seed_order,
)
from mixhound.services.strategies import STRATEGIES, split_pool, strategy_budget, strategy_max_usd
from mixhound.services.verification import ResultVerifier

log = logging.getLogger(__name__)

# A delegated research ends by this share of the orchestrator's time, leaving the rest to
# verify and answer.
DELEGATE_SHARE = 0.75
MIN_DELEGATE_SECONDS = 60.0
MAX_BRIEF = 1000
MAX_GRAPH_CALLS = 15
UNKNOWN_NODE = "Unknown graph node. Use a reference ID or a handle shown by a graph tool."
ORCHESTRATION_NOTE = (
    "\nCall lookup_reference to inspect catalog facts, measured audio and candidate leads "
    "for each reference. Use graph_neighbors to inspect any known connections."
)


@dataclass(frozen=True)
class ReferenceReport:
    """What the orchestrator learns from looking a reference up."""

    reference: DiscoveryReference
    facts: ReferenceFacts
    found: bool
    catalog_down: bool
    # Leads added by the lookup or already available for the restored reference.
    leads: list[dict[str, object]]


@dataclass(frozen=True)
class SourceCheck:
    """One source page the server opened and whether it names the recording."""

    url: str
    matches: bool


@dataclass(frozen=True)
class CandidateReport:
    """What the server established about one candidate."""

    artist: str
    title: str
    confirmed: bool
    confirmed_by: tuple[str, ...] = ()
    year: int | None = None
    listening_urls: list[str] = field(default_factory=list)
    sources: list[SourceCheck] = field(default_factory=list)
    audio_similarity: float | None = None
    audio_evidence: str | None = None
    cover_status: str | None = None


@dataclass(frozen=True)
class DelegateReport:
    """How a delegated strategy research ended."""

    strategy: str
    candidates: list[ResearchCandidate] = field(default_factory=list)
    # A failure code, or why the delegation was refused.
    failure: str | None = None
    partial: bool = False


def delegated_cost(state: RunState) -> float:
    """Estimated cost of the strategy researches that finished so far."""
    return sum(state.usage[name].cost_usd or 0.0 for name in STRATEGIES if name in state.usage)


def delegate_limits(
    state: RunState, elapsed: float, limit: float, own_cost: float | None
) -> DelegateLimits | None:
    """Limits of a new delegated research, or None when too little time or money is left.

    The run's spending cap covers the orchestrator and every delegated research together.
    """
    max_usd = state.run.input.settings.max_usd
    seconds = limit * DELEGATE_SHARE - elapsed
    left = max_usd - (own_cost or 0.0) - delegated_cost(state)
    usd = round(min(strategy_max_usd(max_usd), left), 2)
    if seconds < MIN_DELEGATE_SECONDS or usd <= 0:
        return None
    return DelegateLimits(seconds, usd)


@dataclass(frozen=True)
class RunServices:
    """The services a run's stages and its orchestrator's tools share."""

    seeder: Seeder
    verifier: ResultVerifier
    audio_matcher: AudioMatcher
    steps: ResearchSteps


class AgenticWorkspace:
    """What the orchestrator of one agentic run seeds, verifies and delegates through."""

    def __init__(
        self,
        state: RunState,
        history: RunHistory,
        exclusions: Exclusions,
        services: RunServices,
    ) -> None:
        self.state = state
        self.history = history
        self.seeder = services.seeder
        self.verifier = services.verifier
        self.audio_matcher = services.audio_matcher
        self.steps = services.steps
        self.exclusions = exclusions
        self.prior = prior_candidates(state.prior_research, state.run, exclusions)
        self.preparation = Preparation()
        references = seed_order(state.run.input)
        if state.prior_exploration:
            coverage = reference_yield(state.prior_exploration)
            keys = reference_keys(state.run)
            references.sort(key=lambda ref: coverage[keys.get(str(ref.id), "")] / ref.priority)
        positive = [ref for ref in references if ref.polarity == "positive"][:MAX_SEED_REFERENCES]
        self.seed_ids = {ref.id for ref in positive}
        self.deep = state.run.input.settings.depth == "deep"
        covers = re.search(
            r"\b(?:covers?|кавер\w*)\b",
            f"{state.run.input.instructions} {state.run.input.message}",
            re.IGNORECASE,
        )
        self.catalog_profile: CatalogProfile = "standard"
        if self.deep:
            self.catalog_profile = "deep_covers" if covers else "deep"
        self.tracklists: list[dict[str, str]] = []
        self.reference_keys = reference_keys(state.run)
        self.expansion = Expansion(
            self.seeder.explorer,
            [*positive, *(ref for ref in references if ref.polarity == "negative")],
            state.run.input.feedback,
            self.seeder.sources,
            deep=DeepExpansion(self.catalog_profile, state.exploration, state.prior_exploration)
            if self.deep
            else None,
        )
        state.observed_graph = self.expansion.graph
        self._legacy: list[tuple[DiscoveryReference, list[list[CatalogLead]]]] = []
        # Strategy answers kept for the server-side merge with the orchestrator's answer.
        self.delegated: dict[str, ResearchOutput] = {}
        self._reports: dict[UUID, ReferenceReport] = {}
        self.reference_recordings: dict[UUID, CatalogRecording] = {}
        self._described: list[CatalogRecording] = []
        self._started: set[str] = set()
        self._lookups = asyncio.Lock()
        self._graph_calls = 0
        self._catalog_targets: dict[str, dict[str, object]] = {}
        state.ingest_graph_page = self.ingest_page
        state.ingest_graph_recording = self.ingest_recording
        self._restore_references(references)

    def _restore_references(self, references: list[DiscoveryReference]) -> None:
        snapshot = self.state.research_context_graph
        if snapshot is None:
            return
        loaded = snapshot.restore(self.expansion.graph, self.expansion.pending)
        for reference in references:
            if str(reference.id) in loaded:
                self.expansion.seed(reference, None)
        if loaded:
            self.expansion.restore_feedback()
            self._refresh_pool()

    @property
    def references(self) -> list[DiscoveryReference]:
        """The references worth looking up, highest priority first."""
        return seed_order(self.state.run.input)

    def reference(self, reference_id: str) -> DiscoveryReference | None:
        """A non-neutral reference of the run by its ID."""
        return next((item for item in self.references if str(item.id) == reference_id), None)

    def pending_catalog_research(
        self, notes: Iterable[ResearchCandidate]
    ) -> list[dict[str, object]]:
        """Reserve a small research quota for titled catalog leads from distinct artists."""
        covered = self.state.catalog_research_attempts | {
            candidate_key(note) for note in notes if note.researched
        }
        covered.update(
            candidate_key(note)
            for output in self.delegated.values()
            for note in output.candidates
            if note.researched
        )
        quota = 2 if self.state.run.input.settings.depth == "quick" else 3
        artists = {
            normalize(canonical_name(str(lead["artist"])))
            for lead in self._catalog_targets.values()
        }
        added = []
        for lead in self.preparation.pool:
            if len(self._catalog_targets) >= quota:
                break
            artist, title = lead.get("artist"), lead.get("title")
            if not isinstance(artist, str) or not isinstance(title, str) or not normalize(title):
                continue
            name = normalize(canonical_name(artist))
            key = recording_key(artist, title)
            if name and name not in artists and key not in covered:
                self._catalog_targets[key] = lead
                artists.add(name)
                added.append(lead)
        if added:
            observe("research.catalog_targets", quota=quota, added=added)
        return [lead for key, lead in self._catalog_targets.items() if key not in covered]

    def take_graph_call(self) -> bool:
        """Count one attempt against the run's shared graph tool cap."""
        self.state.check()
        if self._graph_calls >= MAX_GRAPH_CALLS:
            return False
        self._graph_calls += 1
        return True

    def graph_neighbors(self, node: str, kind: str | None) -> str:
        """Show the known connections of a node without catalog I/O."""
        graph = self.expansion.graph
        if key := graph.resolve(node):
            return neighbors(graph, key, kind)
        return UNKNOWN_NODE

    async def expand_node(self, node: str, deadline: float) -> str:
        """Look up one known node within the reference expansion budget."""
        async with self._lookups:
            graph = self.expansion.graph
            key = graph.resolve(node)
            if key is None:
                return UNKNOWN_NODE
            status = await self.expansion.expand_one(key, deadline, self.state.check)
            if status is None:
                self._refresh_pool()
            return neighbors(
                graph, graph.resolve(node) or key, None, status or "Catalog facts added."
            )

    def _refresh_pool(self) -> None:
        graph = self.expansion.graph
        aggregate_traits(graph)
        pool = LeadPool(self.state.run.input, self.exclusions)
        size = POOL_LIMIT if self.deep else DEPTH_BUDGETS[self.state.run.input.settings.depth].pool
        references = {str(ref.id): ref for ref in self.references}
        lastfm = 0
        apply_feedback(graph, self.state.run.input.feedback)
        ranked = rank(graph)
        label_quota = (3 * size + 9) // 10
        per_reference: dict[str, int] = {}
        covered: set[str] = set()
        orders = (
            [lead for lead in ranked if lead.reference_id in references],
            [lead for lead in ranked if lead.group in {"label_scene", "collaborators"}],
            ranked,
        )
        for step, leads in enumerate(orders):
            for lead in leads:
                if len(pool.leads) >= size or (
                    step == 1
                    and sum(
                        item.get("strategy") in {"label_scene", "collaborators"}
                        for item in pool.leads
                    )
                    >= label_quota
                ):
                    break
                if step == 0 and lead.reference_id in covered:
                    continue
                if lead.source == "lastfm" and lastfm >= size // 2:
                    continue
                if step and per_reference.get(lead.reference_id, 0) >= (
                    (size + len(self.seed_ids) - 1) // max(1, len(self.seed_ids))
                ):
                    continue
                ref = references[lead.reference_id]
                entity = graph.nodes[lead.key].entity
                item = CatalogLead(
                    "musicbrainz_relations",
                    entity.artist or entity.name,
                    entity.name if entity.artist else None,
                    lead.source,
                    lead.path[-1][1],
                    lead.url,
                    entity.version,
                )
                if pool.accept(ref, item):
                    lastfm += lead.source == "lastfm"
                    covered.add(lead.reference_id)
                    per_reference[lead.reference_id] = per_reference.get(lead.reference_id, 0) + 1
                    route = "→".join(graph.nodes[right].entity.name for _, _, right in lead.path)
                    pool.leads[-1].update(
                        score=lead.score,
                        strategy=lead.group,
                        path=lead.path,
                        sources=lead.sources,
                        graph_key=lead.key,
                        via=f"{'label' if lead.group == 'label_scene' else lead.group}:{route}",
                    )
        self._add_legacy(pool, size)
        self.preparation.pool[:] = pool.leads
        self.preparation.sparse = self.state.sparse = graph.sparse
        self.state.metrics.pool_size = len(pool.leads)
        self.state.focus_names = lead_artists(pool.leads)

    def _add_legacy(self, pool: LeadPool, size: int) -> None:
        share = (size + len(self.seed_ids) - 1) // max(1, len(self.seed_ids))
        for reference, items in self._legacy:
            pool.interleave([(reference, items)], min(size, len(pool.leads) + share))

    def ingest_page(self, url: str, text: str) -> None:
        """Add confirmed text traits to the graph and refresh the current pool."""
        if page_traits(self.expansion.graph, CatalogSource("web", url), text):
            self._refresh_pool()

    def ingest_recording(self, recording: CatalogRecording) -> None:
        """Reuse richer catalog facts when an ordinary lookup knows a graph recording."""
        self._described.append(recording)
        if self.expansion.reuse(recording):
            self._refresh_pool()

    def update_deep_graph(self, tracks: list[DiscoveryTrack]) -> None:
        """Refresh graph proximity using all the batch's catalog-confirmed recordings."""
        updated = [
            self.expansion.reuse(recording, admit_new=True)
            for track in tracks
            if (recording := self.state.recordings.get(track.id)) is not None
        ]
        if any(updated):
            self._refresh_pool()

    def finish_observations(self) -> None:
        """Keep confirmed catalog replies collected while researching and verifying."""
        for recording in (*self._described, *self.state.catalog_answers.values()):
            if recording is not None:
                self.expansion.reuse(recording, admit_new=True)

    def _seed_reference(
        self, reference: DiscoveryReference, recording: CatalogRecording | None
    ) -> str | None:
        if self.deep and recording is not None and recording.confirmed:
            self.reference_recordings[reference.id] = recording
        snapshot = self.state.research_context_graph
        if snapshot is not None and recording and recording.confirmed and recording.entity_facts:
            snapshot.restore_identity(self.expansion.graph, recording.entity_facts.entity)
        return self.expansion.seed(reference, recording)

    async def lookup_reference(
        self,
        reference: DiscoveryReference,
        *,
        deadline: float | None = None,
        bootstrap: Callable[[DiscoveryReference], Awaitable[None]] | None = None,
    ) -> ReferenceReport:
        """Look a reference up once; a positive one adds its share of leads to the pool."""
        async with self._lookups:
            known = self._reports.get(reference.id)
            if known is not None:
                return known
            self.state.check()
            found = await self.seeder.lookup(
                reference,
                catalog=self.deep or not self.state.catalog_down,
                profile=self.catalog_profile,
            )
            self.state.catalog_down = self.state.catalog_down or found.catalog_down
            self.preparation.facts[reference.id] = found.facts
            old = {
                (item.get("artist"), item.get("title"), item.get("version"))
                for item in self.preparation.pool
                if item.get("reference_id") != str(reference.id)
            }
            if reference.id in self.seed_ids or reference.polarity == "negative":
                root = self._seed_reference(reference, found.recording)
                if root:
                    node = self.expansion.graph.nodes[root]
                    node.audio = found.facts.audio or node.audio
                    found.facts.audio = node.audio
                    await self.expansion.expand(
                        root,
                        negative=reference.polarity == "negative",
                        deadline=deadline
                        if deadline is not None
                        else asyncio.get_running_loop().time() + 20,
                        check=self.state.check,
                        reference=self.reference_keys.get(str(reference.id)),
                    )
                if (
                    reference.id in self.seed_ids
                    and found.recording
                    and not found.recording.entity_facts
                ):
                    self._legacy.append((reference, reference_leads(found.recording)))
                if (
                    reference.id in self.seed_ids
                    and bootstrap
                    and not (
                        found.recording
                        and found.recording.entity_facts
                        and found.recording.entity_facts.texts
                    )
                ):
                    await bootstrap(reference)
            self._collect_tracklists(reference, found.recording)
            self._refresh_pool()
            leads = [
                item
                for item in self.preparation.pool
                if (item.get("artist"), item.get("title"), item.get("version")) not in old
            ]
            for item in leads:
                key = item.get("graph_key")
                if isinstance(key, str):
                    item["node"] = self.expansion.graph.handle(key)
            report = ReferenceReport(
                reference,
                found.facts,
                found=found.recording is not None,
                catalog_down=found.catalog_down,
                leads=leads,
            )
            self._reports[reference.id] = report
            return report

    def _collect_tracklists(
        self, reference: DiscoveryReference, recording: CatalogRecording | None
    ) -> None:
        if not self.deep or reference.id not in self.seed_ids or recording is None:
            return
        facts = recording.entity_facts
        if facts is None:
            return
        for relation in facts.relations:
            if relation.kind in {"broadcast", "mix", "compilation", "co_played"}:
                for url in dict.fromkeys(
                    (relation.target.url, *(source.url for source in relation.sources))
                ):
                    if url and url.startswith(("https://", "http://")):
                        row = {
                            "reference": str(reference.id),
                            "url": url,
                            "name": relation.target.name,
                        }
                        if row not in self.tracklists:
                            self.tracklists.append(row)

    async def verify(self, candidates: list[ResearchCandidate]) -> list[CandidateReport]:
        """Confirm candidates as the server will: catalogs, source pages and audio.

        The checks run on a scratch state, so only the catalog answers carry over to the run;
        the final verification repeats them from the catalog memo and the page and audio caches.
        """
        state = self.state
        scratch = RunState(
            state.run,
            state.cancelled,
            catalog_down=state.catalog_down,
            catalog_answers=state.catalog_answers,
        )
        output = ResearchOutput(sonic_profile=SonicProfile(), candidates=candidates)
        result = research_result(output, state.run.input)
        # The research's own sources; catalog pages added below are reported as confirmation.
        claimed = {track.id: {source.url for source in track.sources} for track in result.results}
        await self.verifier.confirm_catalog(scratch, result)
        await self.verifier.confirm_sources(scratch, result)
        await self.audio_matcher.compare(scratch, result, self.preparation)
        state.catalog_down = scratch.catalog_down
        for answer in scratch.recordings.values():
            self.ingest_recording(answer)
        reports = []
        for track in result.results:
            recording = scratch.recordings.get(track.id)
            confirmed = recording is not None and recording.confirmed
            if track.id in scratch.confirmed and has_sonic_evidence(track):
                state.checked_research.add(metadata_key(track))
            reports.append(
                CandidateReport(
                    track.artist,
                    track.title,
                    confirmed=confirmed,
                    confirmed_by=recording.confirmed_by if recording and confirmed else (),
                    year=track.year,
                    listening_urls=[
                        link.url for link in track.listening_links if link.reachable is True
                    ],
                    sources=[
                        SourceCheck(source.url, source.matches_recording)
                        for source in track.sources
                        if source.matches_recording is not None and source.url in claimed[track.id]
                    ],
                    audio_similarity=track.audio_similarity,
                    audio_evidence=track.audio_analysis_evidence,
                    cover_status=(
                        "confirmed by catalog"
                        if catalog_cover_url(track, recording)
                        else "needs an original-work source or verbatim quote"
                    )
                    if needs_cover_evidence(track)
                    else None,
                )
            )
        return reports

    def strategy_prompt(self, strategy: str, profile: SonicProfile, brief: str) -> str:
        """The prompt of a delegated strategy research: its share of the pool and a brief."""
        run = self.state.run
        share = StrategyShare(
            strategy,
            STRATEGIES[strategy],
            profile,
            split_pool(self.preparation.pool)[strategy],
            strategy_budget(run.input.settings.depth),
            len(STRATEGIES),
        )
        prompt = build_context(run, self.history, self.preparation, share)[0]
        brief = brief.strip()[:MAX_BRIEF]
        return f"{prompt}\nOrchestrator brief: {brief}" if brief else prompt

    async def delegate(
        self, strategy: str, profile: SonicProfile, brief: str, limits: DelegateLimits | None
    ) -> DelegateReport:
        """Run one strategy research; its answer joins the run's candidates server-side."""
        if strategy not in STRATEGIES:
            return DelegateReport(strategy, failure="unknown_strategy")
        if strategy in self._started:
            return DelegateReport(strategy, failure="already_delegated")
        if limits is None:
            return DelegateReport(strategy, failure="no_time_or_budget_left")
        self._started.add(strategy)
        prompt = self.strategy_prompt(strategy, profile, brief)
        try:
            output = await self.steps.delegate(self.state, strategy, prompt, limits)
        except ResearchError as error:
            self.state.check()
            log.warning(
                "discovery_delegate_failed run=%s strategy=%s code=%s",
                self.state.run.id,
                strategy,
                error.code,
            )
            return DelegateReport(strategy, failure=error.code)
        self.delegated[strategy] = output
        failed = self.state.metrics.strategies[strategy].failed
        return DelegateReport(
            strategy, output.candidates, failure=failed, partial=failed is not None
        )

    async def complete(self) -> None:
        """Look up the references the orchestrator skipped, for their measured audio."""
        if self.seeder.audio is None:
            return
        for reference in self.references:
            if reference.id not in self.preparation.facts:
                self.state.check()
                found = await self.seeder.lookup(reference, catalog=not self.state.catalog_down)
                self.state.catalog_down = self.state.catalog_down or found.catalog_down
                self.preparation.facts[reference.id] = found.facts
