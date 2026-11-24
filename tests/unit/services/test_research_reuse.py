from pathlib import Path
from uuid import UUID, uuid4

import pytest

from mixhound.infrastructure.storage.files import FileInvestigationResearch, FileStore
from mixhound.infrastructure.storage.memory import MemoryInvestigationResearch
from mixhound.memory.context import RunHistory
from mixhound.memory.repository import InvestigationResearchRepository
from mixhound.models.domain import DiscoveryReference, DiscoverySettings, now_utc
from mixhound.models.investigation_research import (
    Exploration,
    ExplorationLead,
    InvestigationResearch,
    Origin,
)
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
    reference = positive().model_copy(update={"version_qualifier": "Live"})
    original = await harness.session(reference)
    unrelated = await harness.session(reference)
    seen: list[list[str]] = []
    seen_keys: list[str] = []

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
            seen_keys.extend(
                key for record in state.prior_research for key in record.references.values()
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
    original_runs = (await harness.session_service.get(original.id)).run_ids
    (artifact,) = await repository.read(original.id, original_runs)
    legacy_keys = {
        key: value.removesuffix("live") + "Live" for key, value in artifact.references.items()
    }
    await repository.write(original.id, artifact.model_copy(update={"references": legacy_keys}))
    shared = await harness.session_service.create(
        "Shared", "", [reference], None, investigation_id=original.id
    )
    if files:
        harness.service.research = FileInvestigationResearch(FileStore(tmp_path))
    await execute(shared.id)
    await execute(unrelated.id)
    await execute(shared.id, refresh=True)
    assert seen == [[], ["Unseen"], [], []]
    assert seen_keys == list(artifact.references.values())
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


@pytest.mark.parametrize("files", [True, False])
async def test_deep_checkpoints_preserve_old_artifacts_and_merge_a_second_save(
    tmp_path: Path, files: bool
) -> None:
    repository: InvestigationResearchRepository = (
        FileInvestigationResearch(FileStore(tmp_path)) if files else MemoryInvestigationResearch()
    )
    project = uuid4()
    run_id = uuid4()
    old = InvestigationResearch.model_validate(
        {
            "run_id": run_id,
            "intent": "old",
            "references": {},
            "stages": [],
        }
    )
    assert old.exploration == Exploration()
    direction = ExplorationLead("tracklists", "Look for the curator's compilations")
    seen_page = "https://example.org/episode"
    first = old.model_copy(
        update={
            "exploration": Exploration(
                leads=[direction],
                pages={seen_page},
                yields={"tracklists": (1, 1)},
                provenance={"one": {Origin("tracklists", ("ref",), seen_page, "Artist — Track")}},
            ),
        }
    )
    second = old.model_copy(
        update={
            "exploration": Exploration(queries={"another branch"}, expanded={direction}),
            "verified": {"verified"},
        }
    )
    await repository.write(project, first)
    await repository.write(project, second)
    await repository.write(project, second)
    (stored,) = await repository.read(project, [run_id])
    assert stored.exploration.leads == [direction]
    assert stored.exploration.expanded == {direction}
    assert stored.exploration.queries == {"another branch"}
    assert stored.exploration.pages == {seen_page}
    assert stored.exploration.yields == {"tracklists": (1, 1)}
    assert stored.exploration.provenance == first.exploration.provenance
    assert stored.verified == {"verified"}


async def test_deep_exploration_crosses_investigation_sessions_with_different_references() -> None:
    harness = Harness()
    repository = MemoryInvestigationResearch()
    harness.service.investigations = harness.investigations
    harness.service.research = repository
    seed = positive()
    other_seed = seed.model_copy(update={"title": "Another song", "id": uuid4()})
    original = await harness.session(seed)
    seen: list[tuple[int, int]] = []

    class Executor:
        async def execute(self, state: RunState, history: RunHistory) -> dict[str, object]:
            seen.append((len(state.prior_exploration), len(state.prior_research)))
            state.exploration.queries.add("new directions")
            assert state.checkpoint is not None
            await state.checkpoint()
            assert state.investigation_id is not None
            (saved,) = await repository.read(state.investigation_id, [state.run.id])
            assert saved.exploration.queries == {"new directions"}
            state.run.status = "cancelled"
            state.run.finished_at = now_utc()
            return {}

    harness.service.executor = Executor()

    async def execute(
        session_id: UUID, reference: DiscoveryReference, *, refresh: bool = False
    ) -> None:
        run = await harness.service.create(
            session_id, "Find music", [reference], DiscoverySettings(depth="deep"), refresh=refresh
        )
        await harness.idle()
        saved = await harness.service.get(run.id)
        assert saved.status == "cancelled"

    await execute(original.id, seed)
    shared = await harness.session_service.create(
        "Shared", "", [other_seed], None, investigation_id=original.id
    )
    await execute(shared.id, other_seed)
    await execute(shared.id, other_seed, refresh=True)
    assert seen == [(0, 0), (1, 0), (0, 0)]
