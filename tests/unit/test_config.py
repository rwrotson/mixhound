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
