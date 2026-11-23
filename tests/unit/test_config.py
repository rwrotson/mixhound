import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from mixhound.config import LogSettings, Settings, env_fields, load_settings
from mixhound.infrastructure.skills import load_catalog
from mixhound.services.skills import (
    LINK_SEARCH_SKILL,
    ORCHESTRATION_SKILL,
    RESEARCH_SKILL,
)

ENV_EXAMPLE = Path(__file__).parents[2] / ".env.example"


def test_settings_use_code_defaults() -> None:
    settings = load_settings()

    assert settings.log.level == "INFO"
    assert settings.log.format == "console"
    assert settings.log.dir is None


def test_default_skills_dir_holds_the_packaged_skills() -> None:
    catalog = load_catalog(load_settings().skills_dir)

    assert set(catalog.skills) >= {
        RESEARCH_SKILL,
        LINK_SEARCH_SKILL,
        ORCHESTRATION_SKILL,
    }


def test_nested_environment_variables(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MIXHOUND_LOG__LEVEL", "WARNING")
    monkeypatch.setenv("MIXHOUND_LOG__DIR", str(tmp_path))

    settings = load_settings()

    assert settings.log.level == "WARNING"
    assert settings.log.dir == tmp_path


def test_scoring_weights_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIXHOUND_SCORING__LLM_WEIGHT", "0.4")
    monkeypatch.setenv("MIXHOUND_SCORING__GRAPH_WEIGHT", "0.5")
    monkeypatch.setenv("MIXHOUND_SCORING__AUDIO_WEIGHT", "0")

    weights = load_settings().scoring

    assert (weights.llm_weight, weights.graph_weight, weights.audio_weight) == (0.4, 0.5, 0)


def test_all_scoring_signals_cannot_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIXHOUND_SCORING__LLM_WEIGHT", "0")
    monkeypatch.setenv("MIXHOUND_SCORING__GRAPH_WEIGHT", "0")
    monkeypatch.setenv("MIXHOUND_SCORING__AUDIO_WEIGHT", "0")

    with pytest.raises(ValidationError, match="At least one scoring weight must be positive"):
        load_settings()


def test_process_environment_overrides_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    Path(".env").write_text("MIXHOUND_LOG__LEVEL=ERROR\nMIXHOUND_LOG__FORMAT=json\n")
    monkeypatch.setenv("MIXHOUND_LOG__LEVEL", "DEBUG")

    settings = load_settings()

    assert settings.log.level == "DEBUG"
    assert settings.log.format == "json"


def test_empty_values_fall_back_to_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIXHOUND_LOG__DIR", "")
    assert load_settings().log.dir is None


def test_invalid_level_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIXHOUND_LOG__LEVEL", "LOUD")
    with pytest.raises(ValidationError):
        load_settings()


def test_env_example_parses_to_defaults() -> None:
    assert Settings(_env_file=ENV_EXAMPLE) == Settings()


def test_env_example_documents_every_setting() -> None:
    documented = set(re.findall(r"^#? ?(MIXHOUND_[A-Z_]+)=", ENV_EXAMPLE.read_text(), re.MULTILINE))
    settings = {name for name, _ in env_fields()}

    assert settings - documented == set(), "add new settings to .env.example"
    assert documented - settings == set(), "remove stale settings from .env.example"


def test_every_setting_has_a_description() -> None:
    assert [name for name, field in env_fields() if not field.description] == []


@pytest.mark.parametrize(
    "file_name", ["", ".", "..", "../outside.log", "nested/app.log", "a\\b.log"]
)
def test_log_file_name_must_be_a_basename(file_name: str) -> None:
    with pytest.raises(ValidationError, match="basename"):
        LogSettings(file_name=file_name)


@pytest.mark.parametrize("url", ["http://localhost:3000", "https://127.0.0.2", "http://[::1]:3000"])
def test_langfuse_allows_loopback_origins(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setenv("MIXHOUND_OBSERVABILITY__LANGFUSE_URL", url)
    monkeypatch.setenv("MIXHOUND_OBSERVABILITY__LANGFUSE_PUBLIC_KEY", "test-public")
    monkeypatch.setenv("MIXHOUND_OBSERVABILITY__LANGFUSE_SECRET_KEY", "test-private")
    settings = Settings().observability
    assert str(settings.langfuse_url).rstrip("/") == url
    assert settings.langfuse_public_key is not None
    assert settings.langfuse_public_key.get_secret_value() == "test-public"
    assert settings.langfuse_secret_key is not None
    assert settings.langfuse_secret_key.get_secret_value() == "test-private"
    assert "test-public" not in repr(settings)
    assert "test-private" not in repr(settings)


@pytest.mark.parametrize(
    "url",
    [
        "http://192.0.2.1",
        "https://localhost.example.com",
        "http://127.0.0.1:3000/path",
        "http://127.0.0.1?query",
        "http://127.0.0.1#fragment",
        "http://user@127.0.0.1",
        "http://:custom-secret@127.0.0.1",
    ],
)
def test_langfuse_rejects_other_origins(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setenv("MIXHOUND_OBSERVABILITY__LANGFUSE_URL", url)
    with pytest.raises(ValidationError, match="loopback HTTP origin") as caught:
        Settings()
    assert "custom-secret" not in str(caught.value)


@pytest.mark.parametrize("missing", ["URL", "PUBLIC_KEY", "SECRET_KEY"])
def test_langfuse_requires_complete_settings(monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    values = {"URL": "http://127.0.0.1", "PUBLIC_KEY": "test-public", "SECRET_KEY": "test-private"}
    values.pop(missing)
    for name, value in values.items():
        monkeypatch.setenv(f"MIXHOUND_OBSERVABILITY__LANGFUSE_{name}", value)
    with pytest.raises(ValidationError, match="must be set together") as caught:
        Settings()
    assert "test-public" not in str(caught.value)
    assert "test-private" not in str(caught.value)
