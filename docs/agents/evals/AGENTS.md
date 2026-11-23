# evals

- Measure discovery decision quality with fixed cases in `evals/datasets/discovery.yaml`. Compare quality, runtime, tokens and cost when changing prompts or discovery rules.
- `uv run poe evals run` uses real providers and spends quota or credits. See the [eval README](../../../evals/README.md) for focused runs, options and report comparison.
- Use `tests/unit/evals/` to verify the harness offline through `poe check`.
