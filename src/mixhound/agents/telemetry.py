from collections.abc import Sequence

import structlog
from pydantic_ai import ModelRequestContext, RunContext
from pydantic_ai.capabilities import (
    Hooks,
    RawToolArgs,
    ValidatedToolArgs,
    WrapModelRequestHandler,
    WrapOutputValidateHandler,
    WrapperCapability,
    WrapToolExecuteHandler,
    WrapToolValidateHandler,
)
from pydantic_ai.capabilities.abstract import RawOutput
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RunUsage

from mixhound.services.cache import fingerprint
from mixhound.services.run_state import LlmUsage
from mixhound.services.run_trace import observe, operation, tracing_active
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


async def _model(
    ctx: RunContext[ToolDeps],
    *,
    request_context: ModelRequestContext,
    handler: WrapModelRequestHandler,
) -> ModelResponse:
    with operation(
        "model",
        step=ctx.run_step,
        model=request_context.model.model_id,
        instruction_hash=fingerprint(ctx.deps.call.instructions),
    ):
        response = await handler(request_context)
        observe("model.response", response=response)
        return response


class _TraceModel(WrapperModel):
    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        # PydanticAI applies its history and request processors inside the lifecycle hook.
        params = model_request_parameters
        observe(
            "model.input",
            model=self.wrapped.model_id,
            messages=messages,
            settings=model_settings,
            instructions=params.instruction_parts,
            tools=params.function_tools,
            output_tools=params.output_tools,
            output_object=params.output_object,
            output_mode=params.output_mode,
            thinking=params.thinking,
        )
        return await super().request(messages, model_settings, params)


class _TraceCapability(WrapperCapability[ToolDeps]):
    def get_wrapper_model(self, model: Model) -> Model | None:
        """Observe messages at the prepared model boundary."""
        return _TraceModel(model) if tracing_active() else None


async def _tool(
    ctx: RunContext[ToolDeps],
    *,
    call: ToolCallPart,
    args: ValidatedToolArgs,
    handler: WrapToolExecuteHandler,
    **_: object,
) -> object:
    with operation(
        "tool",
        tool=call.tool_name,
        call_id=call.tool_call_id,
        step=ctx.run_step,
        arguments=call.args,
        validated=args,
    ):
        result: object = await handler(args)
        observe("tool.result", result=result)
        return result


async def _validate_tool(
    ctx: RunContext[ToolDeps],
    *,
    call: ToolCallPart,
    args: RawToolArgs,
    handler: WrapToolValidateHandler,
    **_: object,
) -> ValidatedToolArgs:
    with operation(
        "tool.validation",
        tool=call.tool_name,
        call_id=call.tool_call_id,
        step=ctx.run_step,
        arguments=args,
    ):
        return await handler(args)


async def _validate_output(
    ctx: RunContext[ToolDeps],
    *,
    output: RawOutput,
    handler: WrapOutputValidateHandler,
    **_: object,
) -> object:
    with operation("output.validation", step=ctx.run_step):
        result: object = await handler(output)
        return result


def telemetry() -> WrapperCapability[ToolDeps]:
    """Hooks that log each model request's start, tokens and history size, and tool results."""
    return _TraceCapability(
        wrapped=Hooks(
            before_model_request=_before_request,
            after_model_request=_after_request,
            after_tool_execute=_after_tool,
            model_request=_model,
            tool_execute=_tool,
            tool_validate=_validate_tool,
            output_validate=_validate_output,
        )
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
