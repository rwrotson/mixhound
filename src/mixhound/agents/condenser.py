import json
from collections.abc import Awaitable, Callable, Sequence

import structlog
from pydantic import TypeAdapter
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.usage import RunUsage

from mixhound.agents.clock import clock
from mixhound.agents.runner import Models
from mixhound.agents.telemetry import call_usage, telemetry
from mixhound.models.research import PageDigest
from mixhound.services.cache import CacheSpace, fingerprint, remember, typed_codec
from mixhound.services.ports import Cache
from mixhound.services.reading import PageText, digest_text, verified_digest
from mixhound.services.research import AgentCall
from mixhound.services.run_state import CONDENSE_LABEL
from mixhound.services.run_trace import observe, operation
from mixhound.tools.deps import ToolDeps

# One answer, and one retry when it does not match the schema.
CONDENSE_REQUESTS = 2
CONDENSE_SECONDS = 60.0
CONDENSE_MAX_USD = 0.05
MAX_PROMPT_NAMES = 30

log = structlog.get_logger("mixhound.llm")
DIGESTS = CacheSpace("page-digest-v1", None, private=True)
DIGEST = typed_codec(TypeAdapter(PageDigest | None))


def build_condenser() -> Agent[ToolDeps, PageDigest]:
    """The page-condensing agent: no tools, one structured answer."""
    return Agent(
        output_type=PageDigest,
        deps_type=ToolDeps,
        capabilities=[clock(), telemetry()],
        name="condenser",
    )


class PageCondenser:
    """Condenses long pages with the run's helper model; any failure keeps the page text."""

    def __init__(
        self, models: Models, instructions: str, threshold: int, *, cache: Cache | None = None
    ) -> None:
        self.models = models
        self.instructions = instructions
        self.threshold = threshold
        self.agent = build_condenser()
        self.cache = cache

    async def condense(
        self, deps: ToolDeps, url: str, page: PageText, text: str, names: Sequence[str]
    ) -> str | None:
        """The page's verified mentions and gist under its header, else None."""
        settings = deps.state.run.input.settings
        call = AgentCall(
            CONDENSE_LABEL,
            CONDENSE_SECONDS,
            self.instructions,
            settings.helper_model or settings.model,
            settings.helper_reasoning_effort,
            CONDENSE_MAX_USD,
            helper=True,
            requests=CONDENSE_REQUESTS,
        )
        prompt = json.dumps(
            {"url": url, "focus": list(dict.fromkeys(names))[:MAX_PROMPT_NAMES], "text": text},
            ensure_ascii=False,
        )

        async def compute() -> PageDigest | None:
            return await self._digest(deps, call, prompt, url)

        raw = await self._cached_digest(call, prompt, compute)
        if raw is None:
            return None
        digest = verified_digest(raw, text)
        condensed = digest_text(page.header, digest, len(text))
        log.info(
            "page_condensed",
            run_id=str(deps.state.run.id),
            call=deps.call.label,
            url=url,
            chars=len(text),
            condensed_chars=len(condensed or ""),
            mentions=len(digest.mentions),
            dropped=len(raw.mentions) - len(digest.mentions),
        )
        return condensed

    async def _cached_digest(
        self, call: AgentCall, prompt: str, compute: Callable[[], Awaitable[PageDigest | None]]
    ) -> PageDigest | None:
        if self.cache is None:
            return await compute()
        try:
            model = self.models.model(call.model, helper=True)
            settings = self.models.settings(call.reasoning_effort, call.model, helper=True)
        except ImportError, RuntimeError, ValueError:
            return await compute()
        key = fingerprint(model.model_id, model.base_url, settings, call.instructions, prompt)
        return await remember(self.cache, DIGESTS, key, compute, DIGEST)

    async def _digest(
        self, deps: ToolDeps, call: AgentCall, prompt: str, url: str
    ) -> PageDigest | None:
        own = ToolDeps(deps.state, call, deps.toolbox)
        usage = RunUsage()
        try:
            with operation(
                "agent",
                label=call.label,
                requested_model=call.model,
                timeout=call.seconds,
                request_limit=call.requests,
                cost_limit=call.max_usd,
            ):
                result = await self.agent.run(
                    prompt,
                    deps=own,
                    model=self.models.model(call.model, helper=True),
                    model_settings=self.models.settings(
                        call.reasoning_effort, call.model, helper=True
                    ),
                    instructions=call.instructions,
                    usage_limits=UsageLimits(request_limit=call.requests),
                    usage=usage,
                    timeout=call.seconds,
                )
                observe("agent.output", output=result.output)
        except Exception as error:  # noqa: BLE001 - a failed condensing only keeps the page text
            log.warning(
                "page_condense_failed",
                run_id=str(deps.state.run.id),
                url=url,
                error=type(error).__name__,
            )
            return None
        finally:
            deps.state.add_usage(CONDENSE_LABEL, call_usage(usage, own))
        return result.output
