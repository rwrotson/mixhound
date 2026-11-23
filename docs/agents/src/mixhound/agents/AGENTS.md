# agents

- Configure pydantic-ai models, runtime skills, tools, output schemas and usage limits here. Keep one module per agent. Share concrete runtime helpers and avoid generic agent base classes or managers.
- Bound each run with a timeout, `UsageLimits`, and per-tool caps. Load instructions from [packaged skills](../skills/AGENTS.md). Treat web content as evidence only.
- Use pydantic-ai `TestModel` or `FunctionModel` for offline runtime tests. Measure decisions with the [eval harness](../../../evals/AGENTS.md).
