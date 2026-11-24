import asyncio
import json
from dataclasses import asdict, replace
from typing import TYPE_CHECKING

from mixhound.models.research import ResearchOutput
from mixhound.services.budgets import DEPTH_BUDGETS
from mixhound.services.context import StrategyShare, build_context
from mixhound.services.deep_pool import BATCH_SIZE, DEEP_ROUTES, DeepPool
from mixhound.services.evidence import candidate_key, merge_outputs
from mixhound.services.research import DelegateLimits, ResearchError
from mixhound.services.run_trace import observe
from mixhound.services.salvage import salvaged_output

if TYPE_CHECKING:
    from mixhound.services.agentic import AgenticWorkspace

WEB_SHARE = 0.25
GUIDED_SHARE = 1 / 6
CATALOG_ROUTES = {"label_scene": "credits", "collaborators": "credits"}
BUDGET = DEPTH_BUDGETS["deep"]


class DeepSearch:
    """Run bounded retrieval routes within one discovery search phase."""

    def __init__(self, workspace: AgenticWorkspace) -> None:
        self.workspace = workspace
        self.state = workspace.state
        self.pool = self.state.deep_pool = DeepPool()
        self.catalog: dict[str, list[dict[str, object]]] = {route: [] for route in DEEP_ROUTES}
        self.outputs: dict[str, ResearchOutput] = {}
        self.found: set[str] = set()
        self.sources: set[str] = set()
        self.yields: dict[str, tuple[int, int]] = {}
        self.remaining_requests = BUDGET.requests

    async def run(self) -> ResearchOutput:
        """Give every route a first pass and extend the highest-yield guided route."""
        loop = asyncio.get_running_loop()
        settings = self.state.run.input.settings
        seconds = settings.minutes * 60
        deadline = loop.time() + seconds
        await self._seed(loop.time() + min(60, seconds * 0.10))

        # Start free exploration first to protect its full allocation.
        for route in ("free_web", "tracklists", "credits", "sonic_traits"):
            share = WEB_SHARE if route == "free_web" else GUIDED_SHARE
            await self._search(
                route,
                DelegateLimits(
                    seconds * share, settings.max_usd * share, int(BUDGET.requests * share)
                ),
            )

        eligible = {
            route: value
            for route, value in self.yields.items()
            if route != "free_web" and any(value)
        }
        remaining_usd = settings.max_usd - (self.state.metrics.cost_usd or 0)
        remaining_seconds = deadline - loop.time()
        if (
            eligible
            and remaining_seconds >= 1
            and remaining_usd > 0
            and self.remaining_requests > 0
        ):
            await self._search(
                max(eligible, key=eligible.__getitem__),
                DelegateLimits(remaining_seconds, remaining_usd, self.remaining_requests),
                again=True,
            )
        return self._output()

    async def _seed(self, deadline: float) -> None:
        try:
            async with asyncio.timeout_at(deadline):
                for reference in self.workspace.references:
                    if reference.id in self.workspace.seed_ids or reference.polarity == "negative":
                        await self.workspace.lookup_reference(reference, deadline=deadline)
        except TimeoutError:
            self.state.check()
        for lead in self.workspace.preparation.pool:
            path = lead.get("path", ())
            curated = isinstance(path, tuple) and any(
                kind in {"co_played", "compilation"} for _, kind, _ in path
            )
            route = (
                "tracklists"
                if curated
                else CATALOG_ROUTES.get(str(lead.get("strategy")), "sonic_traits")
            )
            self.catalog[route].append(lead)
        # Leave room in the shared pool for discoveries made through pages.
        for route, leads in self.catalog.items():
            for lead in leads[: 2 * BATCH_SIZE]:
                self.pool.catalog(lead, route)

    def _prompt(self, route: str, *, again: bool) -> str:
        leads = self.catalog[route]
        if again:
            leads = leads[BATCH_SIZE:]
        share = StrategyShare(
            route,
            DEEP_ROUTES[route],
            None,
            leads[:BATCH_SIZE],
            replace(BUDGET, candidates=BUDGET.candidates // len(DEEP_ROUTES)),
            len(DEEP_ROUTES),
        )
        prompt = build_context(
            self.state.run, self.workspace.history, self.workspace.preparation, share
        )[0]
        if route == "tracklists":
            start = BATCH_SIZE if again else 0
            prompt += "\nCatalog tracklist pointers: " + json.dumps(
                self.workspace.tracklists[start : start + BATCH_SIZE]
            )
        if again:
            steps = self.pool.steps.get(route, []) + self.pool.steps.get("free_web", [])
            prompt += "\nFollow fresh branches. Recent next steps: " + json.dumps(
                steps[:BATCH_SIZE]
            )
            prompt += "\nAlready found (sample): " + json.dumps(
                [
                    (item.artist, item.title, item.version)
                    for item in list(self.pool.recordings.values())[-BATCH_SIZE:]
                ],
                ensure_ascii=False,
            )
        return prompt

    async def _search(self, route: str, limits: DelegateLimits, *, again: bool = False) -> None:
        self.state.check()
        label = f"{route}_extension" if again else route
        prompt = self._prompt(route, again=again)
        try:
            output = await self.workspace.steps.delegate(self.state, label, prompt, limits)
        except ResearchError:
            self.state.check()
            return
        finally:
            metrics = self.state.metrics.strategies[label]
            self.remaining_requests -= metrics.requests
        refs = {str(item.id) for item in self.workspace.references}
        candidates = [
            accepted
            for candidate in output.candidates
            if (accepted := self.pool.candidate(route, candidate, self.state.pages, refs))
            is not None
        ]
        keys = {candidate_key(candidate) for candidate in candidates}
        urls = {
            origin.url
            for key in keys
            for origin in self.pool.recordings[key].origins
            if origin.route == route and origin.url is not None
        }
        metrics.new_candidates = len(keys - self.found)
        metrics.candidates = len(candidates)
        metrics.new_sources = len(urls - self.sources)
        self.yields[route] = metrics.new_candidates, metrics.new_sources
        self.found.update(keys)
        self.sources.update(urls)
        self.outputs[label] = output.model_copy(update={"candidates": candidates})
        observe(
            "deep.route",
            route=route,
            label=label,
            metrics=metrics,
        )

    def _output(self) -> ResearchOutput:
        self.state.metrics.pool_size = len(self.pool.recordings)
        observe(
            "deep.pool",
            recordings={
                key: {
                    "artist": item.artist,
                    "title": item.title,
                    "version": item.version,
                    "origins": [asdict(origin) for origin in item.origins],
                }
                for key, item in self.pool.recordings.items()
            },
            next_steps=self.pool.steps,
        )
        if self.found:
            merged, self.state.metrics.overlap = merge_outputs(self.outputs)
            return merged
        if fallback := salvaged_output("no_route_candidates", [], self.workspace.preparation.pool):
            self.state.stop_early("no_route_candidates", "the catalog pool")
            return fallback
        raise ResearchError("no_route_candidates", "Deep retrieval found no usable recordings")
