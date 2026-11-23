# discovery.py

- `DiscoveryExecutor` builds run context, orchestrates research, and screens, verifies, scores and publishes results. The caller persists the run and diagnostics. Preserve cancellation and keep usable partial research through the existing salvage path.
- Keep agent claims provisional until server-side checks pass. Follow the [evidence guide](evidence/AGENTS.md) for publication criteria.
- Consult V1 at `/Users/rwrotson/dev/personal/mixtable/server/src/app/discovery/` when the intent of an inherited rule is unclear. Judge changes to prompts, thresholds, constants and ordering with current run and token metrics from logs and [evals](../../../evals/AGENTS.md).
