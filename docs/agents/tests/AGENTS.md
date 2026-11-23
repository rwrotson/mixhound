# tests

- Mirror the package under `tests/unit/`. Use plain annotated `test_<behaviour>() -> None` functions, `pytest.mark.parametrize`, and `pytest.raises(match=...)`.
- Default tests block network access, run in parallel via xdist, randomize order via pytest-randomly, treat warnings as errors, and time out after 30 seconds. Async tests need no marker. Keep real-service checks opt-in with the `live` marker.
- Run a focused path with `uv run pytest <path>`. Reproduce ordering with `--randomly-seed=<seed>`. Use [evals](../evals/AGENTS.md) for agent decision quality.
