# mixhound

Python 3.14+ worker that finds similar recordings from weighted references, verifies them against catalogs, and returns playable sources through FastAPI. The distribution and import package are both `mixhound`.

## Load instructions by path

For each area of the task, mirror its repo-relative path under [docs/agents](docs/agents/). Read the existing `AGENTS.md` files along that branch from outermost to innermost, then the module's `.md` file if present. For `src/mixhound/services/discovery.py`, read the [service guide](docs/agents/src/mixhound/services/AGENTS.md) and then the [discovery guide](docs/agents/src/mixhound/services/discovery.md).

For settings and environment variables, use the [config guide](docs/agents/src/mixhound/config.md). For startup and shutdown, use the [container guide](docs/agents/src/mixhound/container.md). For tests and discovery quality, see the [test guide](docs/agents/tests/AGENTS.md) and [eval guide](docs/agents/evals/AGENTS.md).

## Commands

```bash
uv sync --all-groups
uv run poe serve
uv run poe check
uv run poe test-fast
uv run poe audit
docker build --target production -t mixhound .
```

## Workflow

- Check `git status` before editing and preserve unrelated changes. Leave commits to the user. After each independently committable change, pause and give a one-line English Conventional Commit message.
- Run `uv run poe check` after code changes and report checks run, skipped, and why. Use non-rewriting checks. The pre-commit Ruff hooks rewrite files.
- Keep the 95% branch coverage threshold and import-linter contracts. Explain necessary lint or type suppressions on the affected line.
- Use `uv add` or `uv remove` for dependency changes, keep `pyproject.toml` and `uv.lock` in sync, and verify with `uv sync --locked --all-groups`. Import only direct dependencies and raise lower bounds when using newer APIs. Review import-linter contracts when a layer starts using a new third-party package.
- Use absolute `mixhound.` imports except relative re-exports in `__init__.py`. Add full annotations and use `X | None`. Mypy runs in strict mode with the Pydantic plugin.
- Write brief, factual English comments and docs. Use one-line docstrings for public classes, functions, and methods that add information beyond the signature. Omit module and test docstrings. Comment non-obvious decisions.
