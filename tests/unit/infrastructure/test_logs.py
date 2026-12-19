import json
import logging
import logging.handlers
from pathlib import Path

import pytest

from mixhound.config import LogSettings
from mixhound.infrastructure.logs import _AppConsoleHandler, _AppFileHandler, setup_logging

_EXPECTED_HANDLER_COUNT = 2


def _app_handlers(logger: logging.Logger) -> list[logging.Handler]:
    return [h for h in logger.handlers if isinstance(h, (_AppFileHandler, _AppConsoleHandler))]


def test_setup_logging_without_dir_logs_only_to_console(
    clean_root_logger: logging.Logger,
) -> None:
    setup_logging(LogSettings())
    assert [type(h) for h in _app_handlers(clean_root_logger)] == [_AppConsoleHandler]


def test_setup_logging_ignores_environment_when_called_without_arguments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clean_root_logger: logging.Logger
) -> None:
    monkeypatch.setenv("MY_LIB_LOG__DIR", str(tmp_path))
    monkeypatch.setenv("MY_LIB_LOG__LEVEL", "ERROR")

    setup_logging()

    assert clean_root_logger.level == logging.INFO
    assert not (tmp_path / "mixhound.log").exists()


def test_setup_logging_creates_log_dir(tmp_path: Path, clean_root_logger: logging.Logger) -> None:
    _ = clean_root_logger
    log_dir = tmp_path / "logs"

    setup_logging(LogSettings(dir=log_dir))

    assert log_dir.exists()


def test_setup_logging_does_not_add_duplicate_handlers(
    tmp_path: Path, clean_root_logger: logging.Logger
) -> None:
    config = LogSettings(dir=tmp_path / "logs")
    setup_logging(config)
    count_after_first = len(_app_handlers(clean_root_logger))

    setup_logging(config)

    assert len(_app_handlers(clean_root_logger)) == count_after_first


def test_setup_logging_preserves_unrelated_handlers(
    tmp_path: Path, clean_root_logger: logging.Logger
) -> None:
    foreign_console = logging.StreamHandler()
    foreign_file = logging.handlers.RotatingFileHandler(tmp_path / "foreign.log")
    clean_root_logger.addHandler(foreign_console)
    clean_root_logger.addHandler(foreign_file)

    config = LogSettings(dir=tmp_path / "app")
    setup_logging(config)
    setup_logging(config)

    assert foreign_console in clean_root_logger.handlers
    assert foreign_file in clean_root_logger.handlers
    assert sum(isinstance(h, _AppFileHandler) for h in clean_root_logger.handlers) == 1
    assert sum(isinstance(h, _AppConsoleHandler) for h in clean_root_logger.handlers) == 1


def test_setup_logging_replaces_own_handlers_on_reconfiguration(
    tmp_path: Path, clean_root_logger: logging.Logger
) -> None:
    setup_logging(LogSettings(dir=tmp_path / "first"))
    previous_file = next(
        handler for handler in clean_root_logger.handlers if isinstance(handler, _AppFileHandler)
    )

    setup_logging(
        LogSettings(
            dir=tmp_path / "second",
            file_name="changed.log",
            file_level="DEBUG",
            console_level="WARNING",
            format="json",
        )
    )

    assert len(_app_handlers(clean_root_logger)) == _EXPECTED_HANDLER_COUNT
    assert previous_file not in clean_root_logger.handlers
    assert previous_file.stream is None
    current_file = next(
        handler for handler in clean_root_logger.handlers if isinstance(handler, _AppFileHandler)
    )
    current_console = next(
        handler for handler in clean_root_logger.handlers if isinstance(handler, _AppConsoleHandler)
    )
    assert Path(current_file.baseFilename) == tmp_path / "second" / "changed.log"
    assert current_file.level == logging.DEBUG
    assert current_console.level == logging.WARNING

    clean_root_logger.warning("reconfigured")
    event = json.loads((tmp_path / "second" / "changed.log").read_text())
    assert event["event"] == "reconfigured"


def test_setup_logging_failed_reconfiguration_keeps_previous_handlers(
    tmp_path: Path, clean_root_logger: logging.Logger
) -> None:
    setup_logging(LogSettings(dir=tmp_path / "working", level="WARNING"))
    previous_handlers = _app_handlers(clean_root_logger)
    occupied = tmp_path / "occupied"
    occupied.write_text("not a directory")

    with pytest.raises(FileExistsError):
        setup_logging(LogSettings(dir=occupied, level="DEBUG"))

    assert _app_handlers(clean_root_logger) == previous_handlers
    assert clean_root_logger.level == logging.WARNING
    clean_root_logger.error("still active")
    event = json.loads((tmp_path / "working" / "mixhound.log").read_text())
    assert event["event"] == "still active"


def test_setup_logging_closes_prepared_handlers_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clean_root_logger: logging.Logger
) -> None:
    closed: list[logging.Handler] = []

    def record_close(handler: logging.Handler) -> None:
        closed.append(handler)

    monkeypatch.setattr(_AppConsoleHandler, "close", record_close)
    occupied = tmp_path / "occupied"
    occupied.write_text("not a directory")

    with pytest.raises(FileExistsError):
        setup_logging(LogSettings(dir=occupied))

    assert [type(handler) for handler in closed] == [_AppConsoleHandler]
    assert _app_handlers(clean_root_logger) == []


def test_setup_logging_sets_root_level(tmp_path: Path, clean_root_logger: logging.Logger) -> None:
    setup_logging(LogSettings(dir=tmp_path / "logs", level="WARNING"))
    assert clean_root_logger.level == logging.WARNING


def test_setup_logging_json_formatter(
    tmp_path: Path, clean_root_logger: logging.Logger, capsys: pytest.CaptureFixture[str]
) -> None:
    config = LogSettings(dir=tmp_path / "logs", format="json")
    setup_logging(config)
    clean_root_logger.warning("json event")

    event = json.loads((tmp_path / "logs" / config.file_name).read_text())
    assert event["event"] == "json event"
    assert json.loads(capsys.readouterr().err)["event"] == "json event"


def test_setup_logging_writes_exceptions_as_json_text(
    tmp_path: Path, clean_root_logger: logging.Logger
) -> None:
    setup_logging(LogSettings(dir=tmp_path))

    try:
        raise RuntimeError("boom")
    except RuntimeError:
        clean_root_logger.exception("failed")

    event = json.loads((tmp_path / "mixhound.log").read_text())
    assert "RuntimeError: boom" in event["exception"]


def test_setup_logging_renders_exceptions_on_console(
    clean_root_logger: logging.Logger, capsys: pytest.CaptureFixture[str]
) -> None:
    setup_logging(LogSettings())
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        clean_root_logger.exception("failed")
    assert "boom" in capsys.readouterr().err


def test_library_records_reach_configured_handlers(
    clean_root_logger: logging.Logger, capsys: pytest.CaptureFixture[str]
) -> None:
    _ = clean_root_logger
    setup_logging(LogSettings(format="json", level="DEBUG"))
    logging.getLogger("mixhound.services.example").debug("from library")

    event = json.loads(capsys.readouterr().err)
    assert event["event"] == "from library"
    assert event["logger"] == "mixhound.services.example"


def test_known_credentials_are_redacted_in_console_and_file(
    tmp_path: Path, clean_root_logger: logging.Logger, capsys: pytest.CaptureFixture[str]
) -> None:
    credential = 'fixture"credential'
    setup_logging(LogSettings(dir=tmp_path, format="json"), secrets=(credential,))
    clean_root_logger.warning("provider failed: %s token=fixture-token", credential)
    console = json.loads(capsys.readouterr().err)
    file = json.loads((tmp_path / "mixhound.log").read_text())
    assert console["event"] == file["event"] == "provider failed: [redacted] [redacted]"


@pytest.mark.parametrize("output", ["json", "console"])
def test_request_urls_are_logged_without_credentials(
    output: str,
    tmp_path: Path,
    clean_root_logger: logging.Logger,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ = clean_root_logger
    setup_logging(
        LogSettings.model_validate({"dir": tmp_path, "format": output}), secrets=("p/a+s=s",)
    )
    log = logging.getLogger("httpx")

    log.info("HTTP Request: GET %s", "https://a.example/v3?part=x&key=unlisted-1&q=song")
    log.info("HTTP Request: GET %s", "https://b.example/2.0?api_key=unlisted-2&format=json")
    log.info("HTTP Request: GET %s", "https://c.example/?client=p%2Fa%2Bs%3Ds&monkey=banana")

    for text in ((tmp_path / "mixhound.log").read_text(), capsys.readouterr().err):
        assert "unlisted" not in text
        assert "p%2Fa" not in text
        assert "q=song" in text
        assert "format=json" in text
        assert "monkey=banana" in text
