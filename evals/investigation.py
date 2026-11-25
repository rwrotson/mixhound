import argparse
import asyncio
import sys
from pathlib import Path

from evals.cases import DiscoveryCase, load_dataset
from evals.task import apply_overrides
from mixhound.config import Settings, StorageSettings
from mixhound.container import Container, open_container
from mixhound.models.domain import DiscoverySession, DiscoverySettings

RUNS_PER_INVESTIGATION = 3


async def _session(
    container: Container,
    case_name: str,
    case: DiscoveryCase,
    search: DiscoverySettings,
) -> DiscoverySession:
    sessions = await container.sessions.list_all()
    if not sessions:
        return await container.sessions.create(
            case_name, case.instructions, case.references, search
        )
    (session,) = sessions
    if (
        session.name != case_name
        or session.settings != search
        or session.instructions != case.instructions
        or [ref.model_dump(exclude={"id", "created_at"}) for ref in session.references]
        != [ref.model_dump(exclude={"id", "created_at"}) for ref in case.references]
    ):
        raise ValueError(f"Saved investigation inputs differ: {container.settings.data_dir}")
    return session


def _progress(message: str) -> None:
    sys.stdout.write(f"{message}\n")
    sys.stdout.flush()


async def investigate(
    case_name: str,
    case: DiscoveryCase,
    settings: Settings,
    depth: str,
    through: int = RUNS_PER_INVESTIGATION,
) -> None:
    """Run the initial search and two follow-ups using the durable application repositories."""
    search = apply_overrides(
        case.settings,
        {
            "depth": depth,
            "minutes": 30,
            "max_usd": 2.0,
            "model": settings.llm.model,
            "helper_model": settings.llm.helper_model or settings.llm.model,
        },
    )
    async with open_container(settings) as container:
        if not container.runs.ready:
            raise RuntimeError(f"ResearchContext storage already in use: {settings.data_dir}")
        session = await _session(container, case_name, case, search)
        _progress(f"{case_name} investigation={session.research_context_id}")
        for index in range(through):
            if index < len(session.run_ids):
                run = await container.runs.get(session.run_ids[index])
            else:
                run = await container.runs.create(
                    session.id, session.instructions, session.references, search
                )
                _progress(f"  {index + 1} started {run.id}")
                async for _ in await container.runs.follow(run.id):
                    pass
                run = await container.runs.get(run.id)
                # The terminal event can precede persistence of exploration and the graph.
                while container.queue.tracked(run.id):  # noqa: ASYNC110 - queue exposes no completion event
                    await asyncio.sleep(0.1)
            if run.finished_at is None:
                raise RuntimeError(f"Run {run.id} has no terminal record")
            status = run.failure_code or run.status
            _progress(f"  {index + 1} {run.id} {status} verified={len(run.results)}")


def main() -> None:
    """Read the fixed input and run one case in its own output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--through",
        type=int,
        choices=range(1, RUNS_PER_INVESTIGATION + 1),
        default=RUNS_PER_INVESTIGATION,
    )
    parser.add_argument("--depth", choices=("deep", "standard", "quick"), default="deep")
    args = parser.parse_args()
    (case,) = load_dataset(args.dataset, [args.case]).cases
    settings = Settings(
        _env_file=args.env_file,
        data_dir=args.out,
        storage=StorageSettings(backend="files"),
    )
    asyncio.run(investigate(args.case, case.inputs, settings, args.depth, args.through))


if __name__ == "__main__":
    main()
