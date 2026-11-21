import json
from collections.abc import Sequence

import structlog
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.usage import RunUsage

from mixhound.agents.clock import clock
from mixhound.agents.runner import Models
from mixhound.agents.telemetry import call_usage, telemetry
from mixhound.models.research import PageDigest
from mixhound.services.reading import PageText, digest_text, verified_digest
from mixhound.services.research import AgentCall
from mixhound.services.run_state import CONDENSE_LABEL
from mixhound.tools.deps import ToolDeps

# One answer, and one retry when it does not match the schema.
CONDENSE_REQUESTS = 2
CONDENSE_SECONDS = 60.0
CONDENSE_MAX_USD = 0.05
MAX_PROMPT_NAMES = 30

log = structlog.get_logger("mixhound.llm")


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

    def __init__(self, models: Models, instructions: str, threshold: int) -> None:
        self.models = models
        self.instructions = instructions
        self.threshold = threshold
        self.agent = build_condenser()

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
        own = ToolDeps(deps.state, call, deps.toolbox)
        prompt = json.dumps(
            {"url": url, "focus": list(dict.fromkeys(names))[:MAX_PROMPT_NAMES], "text": text},
            ensure_ascii=False,
        )
        usage = RunUsage()
        try:
            result = await self.agent.run(
                prompt,
                deps=own,
                model=self.models.model(call.model, helper=True),
                model_settings=self.models.settings(call.reasoning_effort, call.model, helper=True),
                instructions=call.instructions,
                usage_limits=UsageLimits(request_limit=call.requests),
                usage=usage,
                timeout=call.seconds,
            )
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
        digest = verified_digest(result.output, text)
        condensed = digest_text(page.header, digest, len(text))
        log.info(
            "page_condensed",
            run_id=str(deps.state.run.id),
            call=deps.call.label,
            url=url,
            chars=len(text),
            condensed_chars=len(condensed or ""),
            mentions=len(digest.mentions),
            dropped=len(result.output.mentions) - len(digest.mentions),
        )
        return condensed
