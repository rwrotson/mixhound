import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable
from uuid import UUID

from mixhound.memory.context import RunHistory
from mixhound.models.domain import DiscoveryResearchResult, DiscoveryTrack, RouteVerification
from mixhound.services.agentic import AgenticWorkspace
from mixhound.services.deep_search import DeepSearch
from mixhound.services.evidence import Rejection, candidate_key, has_sonic_evidence, research_result
from mixhound.services.evidence.credits import credit_names, performer_keys
from mixhound.services.evidence.requirements import Requirements
from mixhound.services.evidence.verdicts import DeepPublication
from mixhound.services.exclusions import Exclusions, artist_recordings, identity_keys
from mixhound.services.research import ResearchError
from mixhound.services.run_state import RunState
from mixhound.services.run_trace import observe

type VerifyBatch = Callable[
    [RunState, DiscoveryResearchResult, AgenticWorkspace, Exclusions, Requirements],
    Awaitable[tuple[set[UUID], set[UUID]]],
]


class DeepVerification:
    """Check successive pool batches within one run deadline and publication policy."""

    def __init__(
        self, state: RunState, search: DeepSearch, history: RunHistory, requirements: Requirements
    ) -> None:
        self.state = state
        self.search = search
        self.history = history
        self.requirements = requirements
        self.checked: set[str] = set()
        self.identities: set[str] = set()
        self.routes: dict[UUID, set[str]] = {}
        self.covers: set[UUID] = set()
        self.web_only: set[UUID] = set()
        self.accepted = DiscoveryResearchResult()
        self.seconds = 0.0
        self.cost = 0.0
        self.timed_out = False
        self.phase = DiscoveryResearchResult()
        self.prior_performers = artist_recordings(history.tracks, performer_keys)
        self.excluded_performers = {
            name
            for artist in state.run.input.settings.excluded_artists
            for name in credit_names(artist)
        }
        if state.run.input.settings.exclude_reference_artists:
            for ref in state.run.input.references:
                self.excluded_performers.update(credit_names(ref.artist))

    async def first_batch(self, verify: VerifyBatch) -> None:
        """Start checking promptly after the initial routes finish."""
        try:
            await self._batch(verify)
        except ResearchError:
            self.state.check()

    async def finish(self, verify: VerifyBatch) -> None:
        """Check replacements until enough recordings can be published or the pool runs out."""
        while (
            not self.timed_out
            and len(self.phase.results) < self.state.run.input.settings.desired_count
        ):
            if not await self._batch(verify):
                break
        with self.state.enter("publish"):
            self.accepted.sonic_profile = self.search.output().sonic_profile
            rejections = self._preview(trace=True)
            self.state.rejections.extend(rejections)
            run = self.state.run
            run.results = self.phase.results
            run.unverified_leads = self.phase.unverified_leads
            run.sonic_profile = self.phase.sonic_profile
            run.status = "completed"
            self.state.web_discoveries = sum(track.id in self.web_only for track in run.results)
            observe("candidate.publication", result=self.phase, rejections=rejections)

    async def _batch(self, verify: VerifyBatch) -> bool:
        output = self.search.output()
        self.accepted.sonic_profile = output.sonic_profile
        remaining = [item for item in output.candidates if candidate_key(item) not in self.checked]
        count = self.state.run.input.settings.desired_count
        candidates = remaining[:count]
        if not candidates:
            return False
        research = output.model_copy(update={"candidates": candidates})
        batch = research_result(research, self.state.run.input)
        for candidate, track in zip(candidates, batch.results, strict=True):
            key = candidate_key(candidate)
            self.checked.add(key)
            routes = self._routes(key)
            self.routes[track.id] = routes
            for route in routes:
                self._metrics(route).checked += 1
        observe("candidate.initial", research=research, result=batch)
        original_tracks = list(batch.results)
        self.state.metrics.sonic_evidence += sum(map(has_sonic_evidence, original_tracks))
        self.state.salvage = DiscoveryResearchResult(
            results=self.accepted.results + original_tracks, sonic_profile=output.sonic_profile
        )
        started = asyncio.get_running_loop().time()
        spent = self.state.metrics.cost_usd or 0
        try:
            async with asyncio.timeout_at(self.state.deadline):
                covers, web = await verify(
                    self.state,
                    batch,
                    self.search.workspace,
                    self.state.exclusions,
                    self.requirements,
                )
        except TimeoutError:
            self.state.check()
            self.timed_out = True
            self.state.stop_early("timeout", "the candidate batches already checked")
            for track in original_tracks:
                self.state.rejections.append(
                    Rejection(
                        track.artist, track.title, "Verification timed out", "dropped", track.id
                    )
                )
            return False
        finally:
            seconds = asyncio.get_running_loop().time() - started
            cost = (self.state.metrics.cost_usd or 0) - spent
            self.seconds += seconds
            self.cost += cost
            self._allocate_usage(original_tracks, seconds, cost)
        self.covers.update(covers)
        self.web_only.update(web)
        self._accept(batch.results + batch.unverified_leads)
        self._preview()
        if self.state.checkpoint is not None:
            await self.state.checkpoint()
        return True

    def _accept(self, tracks: list[DiscoveryTrack]) -> None:
        for track in tracks:
            if reason := self._exclusion(track):
                self.state.rejections.append(
                    Rejection(track.artist, track.title, reason, "dropped", track.id)
                )
            else:
                self.identities.update(identity_keys(track))
                self.accepted.results.append(track)

    def _exclusion(self, track: DiscoveryTrack) -> str | None:
        keys = performer_keys(track)
        if keys & self.excluded_performers:
            return "Excluded credited performer"
        settings = self.state.run.input.settings
        identities = identity_keys(track)
        if (self.requirements.no_repeat or settings.exclude_previously_proposed_artists) and any(
            self.state.exclusions.blocks_artist(artist, identities, self.prior_performers)
            for artist in keys
        ):
            return "Previously proposed credited performer"
        if self.identities & identities:
            return "Duplicate recording identity across batches"
        return None

    def _preview(self, *, trace: bool = False) -> list[Rejection]:
        self.phase = self.accepted.model_copy()
        policy = DeepPublication(
            self.history.tracks,
            self.state.confirmed,
            self.covers,
            self.requirements.no_repeat,
            trace,
        )
        return policy.apply(self.phase, self.state.run.input.settings, self.state.exclusions)

    def _routes(self, key: str) -> set[str]:
        entry = self.search.pool.recordings.get(key)
        return {origin.route for origin in entry.origins} if entry else {"previous"}

    def _metrics(self, route: str) -> RouteVerification:
        return self.state.metrics.verification_routes.setdefault(route, RouteVerification())

    def _allocate_usage(self, tracks: list[DiscoveryTrack], seconds: float, cost: float) -> None:
        for track in tracks:
            routes = self.routes[track.id]
            share = 1 / (len(tracks) * len(routes))
            for route in routes:
                metrics = self._metrics(route)
                metrics.seconds += seconds * share
                metrics.cost_usd += cost * share

    def _record_retrieval(self) -> None:
        if previous := self.search.outputs.get("previous"):
            metrics = self._metrics("previous")
            metrics.found = len(previous.candidates)
            metrics.unique = len(
                {
                    candidate_key(candidate)
                    for candidate in previous.candidates
                    if candidate_key(candidate) not in self.search.pool.recordings
                }
            )
        for key in self.search.pool.recordings:
            for route in self._routes(key):
                self._metrics(route).unique += 1
        for label, strategy in self.state.metrics.strategies.items():
            metrics = self._metrics(label.removesuffix("_extension"))
            metrics.found += strategy.found
            metrics.seconds += strategy.seconds
            metrics.cost_usd += strategy.cost_usd or 0
            if strategy.failed:
                metrics.reasons[strategy.failed] = metrics.reasons.get(strategy.failed, 0) + 1
        for metrics in self.state.metrics.verification_routes.values():
            if metrics.found == 0:
                metrics.found = metrics.unique
            metrics.seconds = round(metrics.seconds, 3)
            metrics.cost_usd = round(metrics.cost_usd, 4)

    def record_outcomes(self) -> None:
        """Report all attempted routes, including work from a cancelled or failed run."""
        self._record_retrieval()
        published = {track.id for track in self.state.run.results}
        reasons: dict[UUID, Counter[str]] = {}
        for rejection in self.state.rejections:
            if rejection.track_id is not None and rejection.action != "corrected":
                reasons.setdefault(rejection.track_id, Counter())[rejection.reason] += 1
        for identifier, routes in self.routes.items():
            for route in routes:
                metrics = self._metrics(route)
                if identifier in published:
                    metrics.published += 1
                else:
                    metrics.rejected += 1
                    for reason in reasons.get(identifier, {"Insufficient evidence": 1}):
                        metrics.reasons[reason] = metrics.reasons.get(reason, 0) + 1
        observe("deep.verification", routes=self.state.metrics.verification_routes)
