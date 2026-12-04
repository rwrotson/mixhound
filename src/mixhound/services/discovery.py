import asyncio
import json
import logging
from collections.abc import Coroutine
from typing import Literal
from uuid import UUID

from mixhound.memory.context import RunHistory
from mixhound.models.domain import (
    DiscoveryResearchResult,
    DiscoveryTrack,
    SonicProfile,
    now_utc,
)
from mixhound.models.research import ResearchOutput
from mixhound.models.scoring import ScoringWeights
from mixhound.services.agentic import ORCHESTRATION_NOTE, AgenticWorkspace, RunServices
from mixhound.services.audio import AudioMatcher
from mixhound.services.budgets import DEPTH_BUDGETS
from mixhound.services.context import build_context, exclusions_from_history, research_target
from mixhound.services.deep_search import DeepSearch
from mixhound.services.deep_verification import DeepVerification
from mixhound.services.evidence import (
    Rejection,
    ResearchEvidenceError,
    has_sonic_evidence,
    merge_outputs,
    publish_result,
    research_result,
    score_tracks,
    screen_research_result,
    trim_to_target,
)
from mixhound.services.evidence.excerpts import sonic_excerpt_report
from mixhound.services.evidence.requirements import Requirements
from mixhound.services.exclusions import Exclusions
from mixhound.services.listening import missing_links
from mixhound.services.research import ResearchError, ResearchSteps
from mixhound.services.run_state import RESEARCH_STAGE, RunCancelledError, RunState, bounded
from mixhound.services.run_trace import observe
from mixhound.services.salvage import SALVAGE_SOURCE, partial_message, salvaged_output
from mixhound.services.seed import Seeder
from mixhound.services.strategies import STRATEGIES
from mixhound.services.verification import ResultVerifier, promote_album_sources
from mixhound.services.web_research import web_finds, web_metrics

log = logging.getLogger(__name__)


class DiscoveryExecutor:
    """Execute an orchestrated discovery run and publish verified results."""

    def __init__(
        self,
        seeder: Seeder,
        verifier: ResultVerifier,
        audio_matcher: AudioMatcher,
        steps: ResearchSteps,
        scoring: ScoringWeights | None = None,
    ) -> None:
        self.seeder = seeder
        self.verifier = verifier
        self.audio_matcher = audio_matcher
        self.steps = steps
        self.scoring = scoring or ScoringWeights()

    async def execute(self, state: RunState, history: RunHistory) -> dict[str, object]:
        """Run every stage, record on the run how it ended and return its diagnostic.

        Storing the run and the diagnostic is left to the caller.
        """
        state.run.status = "running"
        try:
            await self._research(state, history)
        except (
            RunCancelledError,
            asyncio.CancelledError,
            ResearchError,
            ResearchEvidenceError,
        ) as error:
            _record_failure(state, error)
        except Exception as error:
            log.exception("discovery_run_failed run=%s", state.run.id)
            _record_failure(state, error)
        return _finish(state)

    async def _research(self, state: RunState, history: RunHistory) -> None:
        """Let the orchestrator seed, research and check, then verify and publish as usual."""
        run = state.run
        with state.enter("prepare"):
            state.exclusions = exclusions_from_history(history, run.input)
            workspace = AgenticWorkspace(
                state,
                history,
                state.exclusions,
                RunServices(self.seeder, self.verifier, self.audio_matcher, self.steps),
            )
            # The workspace's pool grows as the orchestrator looks references up.
            state.pool = workspace.preparation.pool
        try:
            if workspace.deep:
                await self._deep(state, workspace, history)
            else:
                with state.enter("context"):
                    prompt, exclusions = build_context(run, history)
                with state.enter(RESEARCH_STAGE):
                    output = await _salvaging(
                        state, self._orchestrate(state, prompt + ORCHESTRATION_NOTE, workspace)
                    )
                await self._finalize(state, output, workspace, exclusions)
        finally:
            if state.research_context_id is not None:
                workspace.finish_observations()

    async def _deep(
        self, state: RunState, workspace: AgenticWorkspace, history: RunHistory
    ) -> None:
        search = DeepSearch(workspace)
        with state.enter(RESEARCH_STAGE):
            await search.first_pass()
        requirements = Requirements.from_input(
            state.run.input, workspace.reference_recordings.values()
        )
        observe("deep.requirements", requirements=requirements)
        checks = DeepVerification(state, search, history, requirements)
        try:
            await checks.first_batch(self._verify)
            with state.enter(RESEARCH_STAGE):
                await search.extend(checks.seconds, checks.cost)
            await checks.finish(self._verify)
        finally:
            checks.record_outcomes()

    async def _orchestrate(
        self, state: RunState, prompt: str, workspace: AgenticWorkspace
    ) -> ResearchOutput:
        """The orchestrator's answer merged with its delegated researches.

        Delegated answers outlive a failed orchestrator.
        """
        try:
            own = await self.steps.orchestrate(state, prompt, workspace)
        except ResearchError as error:
            if not workspace.delegated or state.cancelled():
                raise
            log.warning("discovery_orchestrator_cut_off run=%s code=%s", state.run.id, error.code)
            state.stop_early(error.code, "the strategy researches it delegated")
            own = ResearchOutput(sonic_profile=SonicProfile(), candidates=[])
        if not workspace.delegated:
            return own
        merged, state.metrics.overlap = merge_outputs({RESEARCH_STAGE: own, **workspace.delegated})
        return merged

    async def _finalize(
        self,
        state: RunState,
        output: ResearchOutput,
        workspace: AgenticWorkspace,
        exclusions: Exclusions,
    ) -> None:
        """Screen, verify and publish a research answer."""
        run = state.run
        result = state.salvage = research_result(output, run.input)
        observe("candidate.initial", research=output, result=result)
        state.metrics.candidates = len(result.results) + len(result.unverified_leads)
        state.metrics.sonic_evidence = sum(
            has_sonic_evidence(track) for track in result.results + result.unverified_leads
        )
        await self._verify(state, result, workspace, exclusions)
        state.check()
        run.results = result.results
        run.unverified_leads = result.unverified_leads
        run.sonic_profile = result.sonic_profile
        run.status = "completed"

    @staticmethod
    def _screen_history(state: RunState, result: DiscoveryResearchResult) -> None:
        for tracks in (result.results, result.unverified_leads):
            kept = []
            for track in tracks:
                reason = state.history_rejection(track, "final_verification")
                if reason is None:
                    kept.append(track)
                else:
                    state.rejections.append(
                        Rejection(track.artist, track.title, reason, "dropped", track.id)
                    )
            tracks[:] = kept

    async def _verify(
        self,
        state: RunState,
        result: DiscoveryResearchResult,
        workspace: AgenticWorkspace,
        exclusions: Exclusions,
        requirements: Requirements | None = None,
    ) -> tuple[set[UUID], set[UUID]]:
        """Check identity, source, audio and listening evidence for a batch."""
        run_input = state.run.input
        with state.enter("evidence"):
            state.rejections += screen_research_result(result, run_input, exclusions)
            self._screen_history(state, result)
        with state.enter("catalog"):
            # The catalog request also supplies the recording's service links (V1 expand_links
            # and search_youtube), so the link search below only promotes album pages.
            await self.verifier.confirm_catalog(state, result)
            state.rejections += screen_research_result(result, run_input, exclusions)
            self._screen_history(state, result)
        await self._measure(state, result, workspace, requirements)
        excerpts: dict[UUID, list[str]] = {}
        with state.enter("independent_verification"):
            if requirements is None:
                await self.verifier.confirm_sources(state, result)
            else:

                async def read(track: DiscoveryTrack) -> None:
                    excerpts[track.id] = await self.verifier.scoped_excerpts(state, track)

                await bounded(result.results + result.unverified_leads, read)
        with state.enter("link_search"):
            promote_album_sources(result)
            if run_input.refresh:
                await self.verifier.confirm_links(state, result)
            else:
                await self.verifier.discard_disproved_links(state, result)
        if missing_links(result):
            with state.enter("listening"):
                await self.steps.followup(state, result)
        with state.enter("listening_verification"):
            await self.verifier.confirm_links(state, result)
        with state.enter("publish"):
            tracks = result.results + result.unverified_leads
            if requirements is not None:
                workspace.update_deep_graph(tracks)
            web_only = score_tracks(
                tracks,
                workspace.expansion.graph,
                state.recordings,
                web_finds(state, tracks),
                self.scoring,
            )
            covers = await self.steps.confirm_covers(state, tracks)
            if requirements is None:
                rejections = publish_result(
                    result, run_input, state.confirmed, exclusions, covers=covers
                )
                state.rejections += rejections
                observe("candidate.publication", result=result, rejections=rejections)
                state.web_discoveries = sum(track.id in web_only for track in result.results)
            else:
                self._apply_requirements(state, result, requirements, covers, excerpts)
        return covers, web_only

    async def _measure(
        self,
        state: RunState,
        result: DiscoveryResearchResult,
        workspace: AgenticWorkspace,
        requirements: Requirements | None,
    ) -> None:
        run_input = state.run.input
        with state.enter("audio"):
            await workspace.complete()
            if requirements is not None and requirements.bpm is not None:
                await self.audio_matcher.compare(
                    state, result, workspace.preparation, measure_tempo=True
                )
            else:
                await self.audio_matcher.compare(state, result, workspace.preparation)
            if requirements is None:
                budget = DEPTH_BUDGETS[run_input.settings.depth]
                state.rejections += trim_to_target(
                    result,
                    research_target(run_input.settings.desired_count, budget.candidates),
                    self.scoring,
                )

    @staticmethod
    def _apply_requirements(
        state: RunState,
        result: DiscoveryResearchResult,
        requirements: Requirements,
        covers: set[UUID],
        excerpts: dict[UUID, list[str]],
    ) -> None:
        for tracks in (result.results, result.unverified_leads):
            kept = []
            for track in tracks:
                recording = state.recordings.get(track.id)
                reason = requirements.evaluate(
                    track,
                    recording if recording is not None and recording.confirmed else None,
                    excerpts.get(track.id, []),
                    cover_confirmed=track.id in covers,
                )
                if reason:
                    observe("candidate.requirements", candidate=track.id, reason=reason)
                    state.rejections.append(
                        Rejection(track.artist, track.title, reason, "dropped", track.id)
                    )
                else:
                    kept.append(track)
            tracks[:] = kept


async def _salvaging(
    state: RunState, research: Coroutine[object, object, ResearchOutput]
) -> ResearchOutput:
    """A research's answer; one that failed without usable notes falls back to the recordings
    it looked up and the catalog pool, which are then verified like any answer.
    """
    try:
        return await research
    except ResearchError as error:
        if state.cancelled():
            raise
        output = salvaged_output(error.code, error.described, state.pool)
        if output is None:
            raise
        log.warning(
            "discovery_salvaged_research run=%s code=%s described=%d candidates=%d",
            state.run.id,
            error.code,
            len(error.described),
            len(output.candidates),
        )
        state.stop_early(error.code, SALVAGE_SOURCE)
        return output


def _keep_salvage(state: RunState, code: str) -> None:
    """Keep a failed run's results so far, or its catalog pool, as unverified leads."""
    result = state.salvage
    if result is None:
        output = salvaged_output(code, [], state.pool)
        if output is None:
            return
        result = research_result(output, state.run.input)
    try:
        screen_research_result(result, state.run.input, state.exclusions)
    except Exception:
        log.exception("discovery_salvage_screen_failed run=%s", state.run.id)
        return
    leads = [
        track
        for track in result.results + result.unverified_leads
        if not state.exclusions.is_upgrade(track)
    ]
    if not leads:
        return
    state.run.results = []
    state.run.unverified_leads = leads
    state.run.sonic_profile = result.sonic_profile
    state.run.partial = True


def _finish(state: RunState) -> dict[str, object]:
    """Complete the run's metrics and return its diagnostic."""
    run, metrics = state.run, state.metrics
    run.finished_at = now_utc()
    metrics.verified = len(run.results)
    metrics.leads = len(run.unverified_leads)
    metrics.unresearched = sum(not track.researched for track in run.unverified_leads)
    metrics.dropped = sum(item.action == "dropped" for item in state.rejections)
    metrics.playable = sum(
        any(link.playback_available is True for link in track.listening_links)
        for track in run.results
    )
    run.metrics = metrics
    web = web_metrics(state)
    log.info("discovery_web_research run=%s %s", run.id, json.dumps(web))
    diagnostic: dict[str, object] = {
        "stage": state.stage if run.status == "failed" else run.status,
        "answer": state.answers.get("research", ""),
        "followup_answer": state.answers.get("listening", ""),
    }
    strategy_answers = {
        name: state.answers[name]
        for name in dict.fromkeys((*STRATEGIES, *state.metrics.strategies))
        if name in state.answers
    }
    if strategy_answers:
        diagnostic["strategy_answers"] = strategy_answers
    if state.notes:
        diagnostic["notes"] = state.notes
    if run.status == "completed":
        diagnostic["sonic_excerpts"] = sonic_excerpt_report(run.results, state.pages)
    if run.status == "failed":
        run.failure_message = (
            state.detail[:500] if state.detail else (run.failure_code or "Research failed")
        )
        if run.partial:
            run.failure_message += " Showing unverified partial results."
        diagnostic |= {"failure_code": run.failure_code, "detail": state.detail}
    elif run.status == "completed" and state.stopped is not None:
        code, source = state.stopped
        run.failure_code = code
        run.failure_message = partial_message(code, source)
        diagnostic |= {"failure_code": code, "detail": state.detail}
    settings = run.input.settings
    return {
        "run_id": str(run.id),
        "session_id": str(run.session_id),
        "model": settings.model,
        "finished_at": run.finished_at.isoformat(),
        **diagnostic,
        "partial": run.partial,
        "metrics": metrics.model_dump(mode="json"),
        "reuse": dict(state.reuse_counts),
        **web,
        "rejections": [item.as_dict() for item in state.rejections],
    }


def _record_failure(state: RunState, error: BaseException) -> None:
    """Record on the run how it ended early: cancelled, or failed with a code and detail."""
    observe("run.error", stage=state.stage, error=type(error).__name__, detail=str(error))
    status: Literal["failed", "cancelled"]
    code: str | None
    if isinstance(error, RunCancelledError | asyncio.CancelledError) or (
        isinstance(error, ResearchError) and state.cancelled()
    ):
        status, code = "cancelled", None
    elif isinstance(error, ResearchError):
        status, code, state.detail = "failed", error.code, error.detail
    elif isinstance(error, ResearchEvidenceError):
        status, code, state.detail = "failed", "invalid_result", str(error)
    else:
        status, code, state.detail = "failed", "process_failure", f"{type(error).__name__}: {error}"
    state.run.status = status
    if code is not None:
        state.run.failure_code = code
        _keep_salvage(state, code)
