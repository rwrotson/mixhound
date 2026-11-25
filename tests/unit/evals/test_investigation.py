from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

import pytest

from evals import investigation
from mixhound.config import Settings
from mixhound.container import Container, open_container
from mixhound.memory.context import RunHistory
from mixhound.models.domain import now_utc
from mixhound.services.run_state import RunState
from tests.support.evals import case


async def test_investigation_resumes_with_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: list[tuple[UUID | None, bool, int]] = []

    async def execute(state: RunState, history: RunHistory) -> dict[str, object]:
        observed.append((state.research_context_id, state.run.input.refinement, len(history.runs)))
        state.run.status, state.run.finished_at = "completed", now_utc()
        return {"recorded": True}

    @asynccontextmanager
    async def open_test_container(settings: Settings) -> AsyncIterator[Container]:
        async with open_container(settings) as container:
            monkeypatch.setattr(container.discovery, "execute", execute)
            yield container

    monkeypatch.setattr(investigation, "open_container", open_test_container)
    settings = Settings(_env_file=None, data_dir=tmp_path)
    await investigation.investigate("smoke", case(), settings, "deep", through=1)
    await investigation.investigate("smoke", case(), settings, "deep")
    await investigation.investigate("smoke", case(), settings, "deep")

    research_context_id = observed[0][0]
    assert research_context_id is not None
    assert observed == [
        (research_context_id, False, 0),
        (research_context_id, True, 1),
        (research_context_id, True, 2),
    ]
    assert len(list((tmp_path / "store" / "diagnostics").glob("*.json"))) == 3
