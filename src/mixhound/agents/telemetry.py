from collections.abc import Sequence

import structlog
from pydantic_ai import ModelRequestContext, RunContext
from pydantic_ai.capabilities import Hooks
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.usage import RunUsage

from mixhound.services.run_state import LlmUsage
from mixhound.tools.deps import ToolDeps

log = structlog.get_logger("mixhound.llm")


def history_chars(messages: Sequence[ModelMessage]) -> int:
    """Characters of text a request resends: prompts, tool results, answers and tool calls."""
    total = 0
    for message in messages:
        if isinstance(message, ModelRequest):
            total += sum(len(str(getattr(part, "content", ""))) for part in message.parts)
        else:
            for part in message.parts:
                if isinstance(part, TextPart):
                    total += len(part.content)
                elif isinstance(part, ToolCallPart):
                    total += len(part.args_as_json_str())
    return total


async def _before_request(
    ctx: RunContext[ToolDeps], request_context: ModelRequestContext
) -> ModelRequestContext:
    """Log a request as it starts, so one that never answers shows in the log."""
    deps = ctx.deps
    log.info(
        "llm_request_started",
        run_id=str(deps.state.run.id),
        call=deps.call.label,
        step=ctx.run_step,
        messages=len(request_context.messages),
    )
    return request_context


async def _after_request(
    ctx: RunContext[ToolDeps], *, request_context: ModelRequestContext, response: ModelResponse
) -> ModelResponse:
    deps = ctx.deps
    usage = response.usage
    log.info(
        "llm_request",
        run_id=str(deps.state.run.id),
        call=deps.call.label,
        step=ctx.run_step,
        messages=len(request_context.messages),
        history_chars=history_chars(request_context.messages),
        input_tokens=usage.input_tokens,
        cached_input_tokens=usage.cache_read_tokens,
        output_tokens=usage.output_tokens,
    )
    return response


async def _after_tool(
    ctx: RunContext[ToolDeps],
    *,
    call: ToolCallPart,
    result: object,
    **_: object,
) -> object:
    deps = ctx.deps
    size = len(result) if isinstance(result, str) else len(str(result))
    deps.tool_calls[call.tool_name] += 1
    deps.state.completed_tool_calls[call.tool_name] += 1
    deps.tool_chars[call.tool_name] += size
    log.info(
        "tool_result",
        run_id=str(deps.state.run.id),
        call=deps.call.label,
        tool=call.tool_name,
        chars=size,
    )
    return result


def telemetry() -> Hooks[ToolDeps]:
    """Hooks that log each model request's start, tokens and history size, and tool results."""
    return Hooks(
        before_model_request=_before_request,
        after_model_request=_after_request,
        after_tool_execute=_after_tool,
    )


def call_usage(usage: RunUsage, deps: ToolDeps) -> LlmUsage:
    """One agent call's usage and tool counts, as the run metrics keep them."""
    return LlmUsage(
        cost_usd=float(usage.cost) if usage.cost is not None else None,
        # pydantic-ai counts cache reads as input; V1 metrics keep them apart.
        input_tokens=max(usage.input_tokens - usage.cache_read_tokens, 0),
        cached_input_tokens=usage.cache_read_tokens,
        output_tokens=usage.output_tokens,
        web_searches=deps.searches,
        turns=usage.requests,
        failed_fetches=deps.failed_fetches,
        tool_calls=dict(deps.tool_calls),
        tool_chars=dict(deps.tool_chars),
    )
