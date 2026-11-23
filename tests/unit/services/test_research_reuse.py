from pathlib import Path
from uuid import UUID, uuid4

import pytest

from mixhound.infrastructure.storage.files import FileInvestigationResearch, FileStore
from mixhound.infrastructure.storage.memory import MemoryInvestigationResearch
from mixhound.memory.context import RunHistory
from mixhound.memory.repository import InvestigationResearchRepository
from mixhound.models.domain import DiscoverySettings, now_utc
from mixhound.services.run_state import RunState
from tests.support.factories import candidate
from tests.support.runs import Harness, positive


@pytest.mark.parametrize("files", [True, False])
async def test_partial_artifacts_survive_investigation_sessions_and_refresh_bypasses_them(
    tmp_path: Path,
    files: bool,
) -> None:
    harness = Harness()
    repository: InvestigationResearchRepository = (
        FileInvestigationResearch(FileStore(tmp_path)) if files else MemoryInvestigationResearch()
    )
    harness.service.investigations = harness.investigations
    harness.service.research = repository
    reference = positive()
    original = await harness.session(reference)
    unrelated = await harness.session(reference)
    seen: list[list[str]] = []

    class Executor:
        async def execute(self, state: RunState, history: RunHistory) -> dict[str, object]:
            seen.append(
                [
                    item.title
                    for record in state.prior_research
                    for stage in record.stages
                    for item in stage.output.candidates
                ]
            )
            state.draft_notes["traits"] = [candidate(title="Unseen")]
            state.run.status = "cancelled"
            state.run.finished_at = now_utc()
            return {}

    harness.service.executor = Executor()

    async def execute(session_id: UUID, *, refresh: bool = False) -> None:
        run = await harness.service.create(
            session_id, "Find music", [reference], DiscoverySettings(), refresh=refresh
        )
        await harness.idle()
        stored = await harness.service.get(run.id)
        assert stored.input.refresh is refresh
        assert stored.status == "cancelled"

    await execute(original.id)
    shared = await harness.session_service.create(
        "Shared", "", [reference], None, investigation_id=original.id
    )
    if files:
        harness.service.research = FileInvestigationResearch(FileStore(tmp_path))
    await execute(shared.id)
    await execute(unrelated.id)
    await execute(shared.id, refresh=True)
    assert seen == [[], ["Unseen"], [], []]
    run_ids = (await harness.session_service.get(original.id)).run_ids
    records = await repository.read(original.id, [*run_ids, uuid4()])
    assert len(records) == 1
    assert records[0].stages[0].complete is False
    assert not await repository.read(unrelated.id, run_ids)

    if files:
        corrupt = uuid4()
        directory = tmp_path / "investigations" / str(original.id) / "research"
        (directory / f"{corrupt}.json").write_text("broken", encoding="utf-8")
        assert await repository.read(original.id, [corrupt, *run_ids]) == records
