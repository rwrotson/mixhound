import asyncio
from pathlib import Path
from typing import Literal

import pytest
from pydantic import SecretStr
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.models.test import TestModel

from mixhound.config import LlmSettings
from mixhound.infrastructure.llm.claude_code import ClaudeCodeModel
from mixhound.infrastructure.llm.factory import ModelFactory, _falls_back


def factory(environ: dict[str, str] | None = None, **settings: object) -> ModelFactory:
    return ModelFactory(LlmSettings.model_validate(settings), environ or {})


async def test_default_model_is_claude_code_and_cached() -> None:
    models = factory()
    model = models.model()
    assert isinstance(model, ClaudeCodeModel)
    assert model.model_name == "sonnet"
    assert models.model("claude-code:sonnet") is model
    await models.aclose()


async def test_claude_code_options_come_from_settings() -> None:
    models = factory(
        {"CLAUDE_CODE_SESSION_ID": "parent", "HOME": "/home"},
        claude_cli_path="/opt/claude",
        claude_allow_usage_credits=True,
    )
    model = models.model("claude-code:opus")
    assert isinstance(model, ClaudeCodeModel)
    transport = model.transport
    sdk = transport.sdk_options
    assert sdk.cli_path == Path("/opt/claude")
    assert sdk.env == {"CLAUDE_CODE_SESSION_ID": ""}
    assert sdk.fallback_model == "sonnet"
    assert sdk.tools == []
    assert transport.limits.allow_usage_credits
    await models.aclose()


async def test_sonnet_has_no_sdk_fallback() -> None:
    models = factory()
    model = models.model("claude-code:sonnet")
    assert isinstance(model, ClaudeCodeModel)
    assert model.transport.sdk_options.fallback_model is None
    await models.aclose()


def primary(model: object) -> object:
    """The model a self-retrying FallbackModel wraps."""
    assert isinstance(model, FallbackModel)
    assert model.models[0] is model.models[1]
    return model.models[0]


def test_helper_default_prefers_helper_model() -> None:
    models = factory(model="test", helper_model="openrouter:openai/cheap", openrouter_api_key="key")
    assert isinstance(primary(models.model(helper=True)), OpenRouterModel)
    assert isinstance(primary(models.model()), TestModel)
    assert isinstance(primary(models.model("test", helper=True)), TestModel)


def test_other_names_go_through_pydantic_ai() -> None:
    assert isinstance(primary(factory().model("test")), TestModel)


def test_fallback_equal_to_the_model_retries_it() -> None:
    models = factory(model="test", fallback_model="test")
    assert isinstance(primary(models.model()), TestModel)


async def test_stalled_request_is_retried_once() -> None:
    calls = 0

    async def answer(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(5)
        return ModelResponse(parts=[TextPart("ok")])

    models = factory(model="test", request_timeout=0.2)
    function = FunctionModel(answer)
    models._models["function"] = FallbackModel(function, function, fallback_on=_falls_back)
    result = await Agent(models.model("function")).run(
        "hi", model_settings=models.settings(None, "function")
    )
    assert result.output == "ok"
    assert calls == 2


def test_fallback_wraps_every_other_model() -> None:
    models = factory(
        model="test",
        fallback_model="openrouter:openai/backup",
        openrouter_api_key=SecretStr("key"),
    )
    model = models.model()
    assert isinstance(model, FallbackModel)
    assert isinstance(model.models[1], OpenRouterModel)
    assert isinstance(primary(models.model("openrouter:openai/backup")), OpenRouterModel)


@pytest.mark.parametrize(
    ("effort", "thinking"),
    [("low", "low"), ("xhigh", "xhigh"), ("max", "max"), ("ultra", "max")],
)
def test_effort_maps_to_thinking(
    effort: Literal["low", "xhigh", "max", "ultra"], thinking: str
) -> None:
    assert factory(max_tokens=None).settings(effort) == {"thinking": thinking}


def test_no_effort_keeps_model_default() -> None:
    assert factory(max_tokens=None).settings(None) == {}


def test_output_ceiling_and_deadline_apply_to_api_models_only() -> None:
    models = factory(
        model="openrouter:z-ai/glm",
        helper_model="claude-code:haiku",
        max_tokens=4096,
        request_timeout=60,
    )
    assert models.settings("high") == {
        "thinking": "high",
        "max_tokens": 4096,
        "request_timeout": 60,
    }
    assert models.settings(None, "openai:gpt") == {"max_tokens": 4096, "request_timeout": 60}
    assert models.settings("high", "claude-code:sonnet") == {"thinking": "high"}
    assert models.settings(None, helper=True) == {}


def test_output_ceiling_is_on_by_default() -> None:
    assert factory(model="test").settings(None) == {
        "max_tokens": 32768,
        "request_timeout": 180.0,
    }


def test_only_api_failures_fall_back() -> None:
    assert not _falls_back(ValueError("a bug"))
